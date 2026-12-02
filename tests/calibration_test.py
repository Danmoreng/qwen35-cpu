import importlib.util
import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
spec = importlib.util.spec_from_file_location('fit', ROOT/'scripts/fit-dot4-quant.py')
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)


class CalibrationTest(unittest.TestCase):
    def test_independent_basis(self):
        h = np.array([[1.]])
        for _ in range(7):
            h = np.block([[h, h], [h, -h]])
        r = h @ np.diag(fit.signs(128)) / np.sqrt(128)
        x = np.random.default_rng(7).normal(size=(16, 128))
        w = np.random.default_rng(9).normal(size=(8, 128))
        np.testing.assert_allclose(fit.rotate(x), x@r.T, atol=1e-13)
        np.testing.assert_allclose(x@w.T, fit.rotate(x)@fit.rotate(w).T, atol=1e-12)
        g = x.T@x/len(x)
        np.testing.assert_allclose(np.mean(fit.rotate(x)**2, axis=0), np.diag(r@g@r.T), atol=1e-13)
        self.assertGreater(np.max(np.abs(np.diag(g)-np.diag(r@g@r.T))), .1)

    def test_native_basis(self):
        native = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'build/q4_quantizer_test.exe'
        output = subprocess.check_output([str(native), '--basis-fixture'], text=True)
        x = (np.arange(128)-64)*.03125
        np.testing.assert_allclose(np.fromstring(output, sep=' '), fit.rotate(x), atol=1e-6)

    def test_native_q4_calibration(self):
        prepare = runpy.run_path(str(ROOT / 'scripts/prepare-native-q4-calibration.py'))['prepare']
        head = 'model.language_model.embed_tokens.weight'
        header = struct.Struct('<8sQQIQ')
        # The off-diagonal entries change the importance after rotation.
        moment = np.eye(128, dtype='<f4')
        moment[2, 8] = moment[8, 2] = 0.25
        upper = np.eye(128, dtype='<f4')
        transform = fit.rotate(np.eye(128))
        rotated = transform.T @ moment @ transform
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind, magic, suffix, values in (
                ('importance', b'Q35CAL1\0', 'cal', np.full(128, 2, dtype='<f4')),
                ('covariance', b'Q35COV1\0', 'cov', np.stack((moment, upper))),
            ):
                folder = root / kind
                folder.mkdir()
                (folder / 'manifest.json').write_text(json.dumps(dict(version=1, docs=1, damping=.01)))
                for name in ('body', head):
                    (folder / f'{name}.{suffix}').write_bytes(
                        header.pack(magic, 128, 0, 0, 512) + values.tobytes())
            output = root / 'prepared'
            prepare(root / 'importance', root / 'covariance', output)
            for name, expected, damping in (('body', moment, .03), (head, rotated, .003)):
                raw = (output / 'covariance' / f'{name}.cov').read_bytes()
                seed, basis = (fit.SEED, 1) if name == head else (0, 0)
                self.assertEqual(header.unpack_from(raw), (b'Q35COV1\0', 128, seed, basis, 512))
                h, u = np.frombuffer(raw, '<f4', offset=header.size).reshape(2, 128, 128)
                np.testing.assert_allclose(h, expected, atol=1e-7)
                u = u.astype(np.float64)
                np.testing.assert_allclose((u.T @ u) @ (h + damping * np.eye(128)), np.eye(128), atol=2e-6)
            raw = (output / 'importance' / f'{head}.cal').read_bytes()
            np.testing.assert_allclose(np.frombuffer(raw, '<f4', offset=header.size), 2 * rotated.diagonal())


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
