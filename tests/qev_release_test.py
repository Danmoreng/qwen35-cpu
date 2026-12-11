"""Offline regression checks for pinned decision model downloads and publication."""
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from qev_releases import RELEASES, SOURCE_REVISION, validate_candidate


class DecisionPackages(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(len({entry.repository for entry in RELEASES.values()}), len(RELEASES))
        self.assertEqual(len({entry.sha256 for entry in RELEASES.values()}), len(RELEASES))
        for entry in RELEASES.values():
            self.assertRegex(entry.revision, '^[0-9a-f]{40}$')
            self.assertRegex(entry.sha256, '^[0-9a-f]{64}$')
            meta = dict(base_model='labqoat/qev-0.8b', source_revision=SOURCE_REVISION,
                        artifact_sha256=entry.sha256)
            validate_candidate(entry.repository, meta)
            for other in RELEASES.values():
                if entry != other:
                    with self.assertRaises(ValueError):
                        validate_candidate(other.repository, meta)
            for field in meta:
                with self.assertRaises(ValueError):
                    validate_candidate(entry.repository, dict(meta, **{field: 'unexpected'}))

    def test_wrong_variant_rejected_before_weights(self):
        script = runpy.run_path(str(SCRIPTS / 'download-qev-model.py'))
        for variant in ('q4-425', 'native-q4'):
            selected = RELEASES[variant]
            other = next(r for r in RELEASES.values() if r != selected)
            data = ''.join(f'{other.sha256}  {name}\n' for name in script['FILES'])
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'model'
                args = ['download-qev-model.py', '--output', str(output)]
                if variant != 'q4-425':
                    args += ['--variant', variant]
                with patch.object(sys, 'argv', args), patch('urllib.request.urlopen', return_value=io.BytesIO(data.encode())) as get:
                    with self.assertRaisesRegex(ValueError, 'Unexpected model manifest'):
                        script['main']()
                    get.assert_called_once_with(
                        f'https://huggingface.co/{selected.repository}/resolve/{selected.revision}/SHA256SUMS',
                        timeout=60)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
