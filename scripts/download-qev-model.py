#!/usr/bin/env python3
"""Download the pinned public qev runtime files and verify their checksums."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

from qev_releases import RELEASES

FILES = ('model.q35h', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
         'vocab.json', 'merges.txt', 'qev_config.json', 'LICENSE', 'NOTICE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=RELEASES, default='q4-425',
                        help='Use native-q4 for the 466 MB mixed-precision checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('Choose a new destination directory')
    release = RELEASES[args.variant]
    base = f'https://huggingface.co/{release.repository}/resolve/{release.revision}'
    with urllib.request.urlopen(base + '/SHA256SUMS', timeout=60) as response:
        manifest_text = response.read().decode()
    manifest = {}
    for line in manifest_text.splitlines():
        digest, name = line.split('  ', 1)
        if name in manifest or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid checksum manifest')
        manifest[name] = digest
    if manifest.get('model.q35h') != release.sha256 or any(name not in manifest for name in FILES):
        raise ValueError('Unexpected model manifest')
    args.output.mkdir(parents=True)
    for name in FILES:
        target = args.output / name
        temporary = target.with_suffix(target.suffix + '.part')
        digest = hashlib.sha256()
        with urllib.request.urlopen(base + '/' + name, timeout=120) as source, temporary.open('wb') as output:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk); output.write(chunk)
        if digest.hexdigest() != manifest[name]: raise ValueError('Checksum mismatch: ' + name)
        temporary.replace(target)
    (args.output / 'SHA256SUMS').write_text(''.join(f'{manifest[name]}  {name}\n' for name in FILES))
    print(f'Verified {release.repository}@{release.revision} in {args.output}')


if __name__ == '__main__': main()
