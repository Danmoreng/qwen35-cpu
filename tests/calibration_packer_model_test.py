"""Optional model-backed rejection checks for the offline calibration container."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--packer', type=Path, required=True)
parser.add_argument('--model-dir', required=True)
parser.add_argument('--calibration', type=Path, required=True)
args = parser.parse_args()
name = 'model.language_model.embed_tokens.weight.cal'
original = (args.calibration/name).read_bytes()
variants = {}
for label, offset, fmt, value in [('columns',8,'Q',1025), ('seed',16,'Q',1),
                                  ('basis',24,'I',1), ('samples',28,'Q',0), ('negative',36,'f',-1)]:
    data = bytearray(original)
    struct.pack_into('<'+fmt, data, offset, value)
    variants[label] = data
variants['truncated'] = original[:20]
variants['trailing'] = original+b'!'
variants['identity-in-h128-head'] = original
for label, data in variants.items():
    with tempfile.TemporaryDirectory(prefix='q35-calibration-') as tmp:
        root = Path(tmp)
        (root/'manifest.json').write_text('{}')
        (root/name).write_bytes(data)
        output = root/'invalid.q35h'
        command = [str(args.packer.resolve()), '--hf-model-dir', args.model_dir,
                   '--output', str(output), '--quantizer', 'mse16', '--importance-dir', str(root)]
        if label == 'identity-in-h128-head':
            command.extend(['--head-basis', 'h128'])
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 5 or output.exists() or list(root.glob('*.partial.*')):
            raise AssertionError(f'Invalid calibration was not rejected cleanly: {label}: {result.stderr}')
        if label == 'identity-in-h128-head' and 'Missing/incompatible calibration basis, seed or shape: model.language_model.embed_tokens.weight' not in result.stderr:
            raise AssertionError(f'Expected the rotated head to reject identity statistics: {result.stderr}')
        print(f'Rejected {label} calibration and removed partial output')
