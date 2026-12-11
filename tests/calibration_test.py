import hashlib
import importlib.util
import json
import os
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
    @unittest.skipUnless(os.environ.get('QEV_MODEL_DIR'), 'requires Qev tokenizer and decider-ai')
    def test_native_q4_supplement(self):
        import qev_supplement
        spec = importlib.util.spec_from_file_location('adapter', ROOT / 'scripts/qev-cpu.py')
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        rows, _ = qev_supplement.generate(adapter, adapter.TokenizerAdapter(Path(os.environ['QEV_MODEL_DIR'])))
        self.assertEqual(len(rows), 256)
        self.assertEqual(sum(len(row['tokens']) for row in rows), 31268)
        digest = hashlib.sha256()
        for row in rows:
            ids = ','.join(map(str, row['tokens'])).encode('ascii')
            digest.update((hashlib.sha256(ids).hexdigest() + '\n').encode('ascii'))
        self.assertEqual(digest.hexdigest(), 'e5a0f732fc692cbdb1a97c25066865e89c41451f4d6eac58587e533605501af0')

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

    def test_qev_snapshot_document_counts(self):
        save = runpy.run_path(str(ROOT / 'scripts/collect-qev-calibration.py'))['save_diagonal']
        manifest = runpy.run_path(str(ROOT / 'scripts/fit-block-covariance.py'))['fitting_manifest']
        prepare = runpy.run_path(str(ROOT / 'scripts/prepare-native-q4-calibration.py'))['prepare']
        head = 'model.language_model.embed_tokens.weight'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            importance, covariance = root / 'importance', root / 'covariance'
            for requests in (None, 0, True):
                with self.assertRaises(ValueError):
                    save(importance, {}, {}, {}, dict(requests=requests))
            save(importance, {head: np.ones(128)}, {head: 2}, {head: 0}, dict(requests=2))
            covariance.mkdir()
            values = np.stack([np.eye(128), np.eye(128)]).astype('<f4')
            (covariance / f'{head}.cov').write_bytes(
                struct.pack('<8sQQIQ', b'Q35COV1\0', 128, 0, 0, 2) + values.tobytes())
            source = dict(captures=[dict(id='first'), dict(id='second')], snapshots=[2, 1024])
            path = covariance / 'manifest.json'
            path.write_text(json.dumps(manifest(source, .01)))
            prepare(importance, covariance, root / 'prepared')
            for kind in ('importance', 'covariance'):
                saved = json.loads((root / 'prepared' / kind / 'manifest.json').read_text())
                self.assertEqual(saved['docs'], 2)
            source['captures'].pop()
            path.write_text(json.dumps(manifest(source, .01)))
            with self.assertRaisesRegex(ValueError, 'different document counts'):
                prepare(importance, covariance, root / 'mismatch')
        self.assertEqual(manifest(dict(documents=[dict(id='doc')]), .01)['docs'], 1)
        for source in ({}, dict(captures=[])):
            with self.assertRaises(ValueError):
                manifest(source, .01)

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
