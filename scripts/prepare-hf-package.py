#!/usr/bin/env python3
"""Prepare an allowlisted, independently usable model repository. No upload."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


EVIDENCE = Path('docs/results/native-q4-2026-12-02/calibration.json')
REPORT = 'docs/benchmarks/native-q4-2026-12-02.md'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for data in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--artifact', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--license-file', type=Path, help='Upstream license when absent from the source snapshot')
    p.add_argument('--engine-url', default='https://github.com/Danmoreng/qwen35-cpu')
    args = p.parse_args()
    required = ['config.json', 'tokenizer.json', 'tokenizer_config.json',
                'vocab.json', 'merges.txt', 'chat_template.jinja', 'LICENSE']
    source_files = {name: args.source / name for name in required}
    if args.license_file is not None:
        source_files['LICENSE'] = args.license_file
    evidence = json.loads(EVIDENCE.read_text())
    for name, path in source_files.items():
        if not path.is_file() or digest(path) != evidence['source_files_sha256'][name]:
            raise ValueError(f'Missing or unexpected source file: {name}')
    if not args.artifact.is_file():
        raise ValueError('Missing packed artifact')
    artifact_hash = digest(args.artifact)
    if artifact_hash != evidence['artifact_sha256'] or args.artifact.stat().st_size != evidence['artifact_bytes']:
        raise ValueError('Artifact differs from the validated release candidate')
    source_hashes = {file.name: digest(file) for file in sorted(args.source.glob('*.safetensors'))}
    if source_hashes != evidence['source_shard_sha256']:
        raise ValueError('BF16 source shards differ from the validated release inputs')
    provenance = {}
    sidecar_hashes = {}
    for kind in ('quantization', 'precision', 'calibration', 'covariance'):
        path = args.artifact.with_name(f'{args.artifact.name}.{kind}.json')
        provenance[kind] = json.loads(path.read_text())
        sidecar_hashes[kind] = digest(path)
    if sidecar_hashes != evidence['packer_sidecar_sha256']:
        raise ValueError('Packer sidecars differ from the verified Native Q4 reproduction')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    report_url = f'{args.engine_url}/blob/{revision}/{REPORT}'
    args.output.mkdir(parents=True, exist_ok=False)
    for name, path in source_files.items():
        shutil.copyfile(path, args.output / name)
    shutil.copyfile(args.artifact, args.output / 'model.q35h')
    recipe = dict(evidence, engine_revision=revision, packer_provenance=provenance,
                  validation_report=report_url)
    (args.output / 'quantization.json').write_text(json.dumps(recipe, indent=2) + '\n', encoding='utf-8')
    notice = ('Derived from Qwen/Qwen3.5-0.8B by Qwen, licensed under Apache-2.0.\n'
              'Modifications: text-only extraction, H128 IQ4_NL and mixed Q8 quantization, and CPU DOT4 packing.\n'
              'Vision and MTP/draft weights are omitted. Original tokenizer/configuration retained.\n')
    if (args.source / 'NOTICE').is_file():
        notice += '\nOriginal NOTICE:\n' + (args.source / 'NOTICE').read_text(encoding='utf-8')
    (args.output / 'NOTICE').write_text(notice, encoding='utf-8')
    card = Path('docs/model-card.md').read_text(encoding='utf-8')
    for key, value in {'ENGINE_URL': args.engine_url, 'ENGINE_REVISION': revision,
                       'SHA256': artifact_hash}.items():
        card = card.replace('@' + key + '@', value)
    (args.output / 'README.md').write_text(card, encoding='utf-8')
    manifest = ''.join(f'{digest(file)}  {file.name}\n' for file in sorted(args.output.iterdir()) if file.is_file())
    (args.output / 'SHA256SUMS').write_bytes(manifest.encode('ascii'))
    print(f'Prepared {args.output}; no files uploaded.')


if __name__ == '__main__':
    main()
