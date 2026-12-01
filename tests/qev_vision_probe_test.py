#!/usr/bin/env python3
"""Exercise the optional native QEV image probe with a non-square image pair."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib


def png_chunk(kind, contents):
    payload = kind + contents
    return struct.pack('>I', len(contents)) + payload + struct.pack('>I', zlib.crc32(payload))


def write_image(path, center_x):
    width, height = 384, 224
    pixels = bytearray()
    for y in range(height):
        pixels.append(0)
        for x in range(width):
            red = (x - center_x)**2 + (y - height // 2)**2 < 48**2
            pixels.extend((255, 0, 0) if red else (255, 255, 255))
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', header)
                     + png_chunk(b'IDAT', zlib.compress(pixels)) + png_chunk(b'IEND', b''))


def run(args, folder, requests, chunk):
    command = [str(args.probe), str(args.model_dir), str(args.projector),
               str(requests), str(folder), str(args.threads), str(chunk)]
    if args.expand_q8:
        command.append('--expand-q8')
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [row['id'] for row in rows] == ['left', 'right']
    for row in rows:
        answer = row['answers']['side']
        assert row['image_grid'] == [12, 7] and row['image_tokens'] == 84, row
        assert row['input_tokens'] > row['image_tokens'], row
        assert answer['type'] == 'choice' and answer['choice'] == row['id'], row
        assert set(answer['probabilities']) == {'left', 'right'}, row
    return rows


def check_projector_only(args, folder, requests):
    profile = folder / 'profile.json'
    command = [str(args.probe), '--projector-only', str(args.projector), str(requests),
               str(folder), str(args.threads), '196']
    if args.expand_q8:
        command.append('--expand-q8')
    command.extend(['--profile-json', str(profile)])
    subprocess.run(command, capture_output=True, check=True, timeout=120)
    stats = json.loads(profile.read_text())
    assert stats['images'] == 2 and stats['peak_rss_bytes'] > 0, stats
    assert [row['image_grid'] for row in stats['samples']] == [[12, 7], [12, 7]], stats
    (folder / 'left.png').write_bytes(b'Not an image')
    malformed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert malformed.returncode != 0 and 'Expected a readable image' in malformed.stderr, malformed.stderr
    header = struct.pack('>IIBBBBB', 16000, 1, 8, 2, 0, 0, 0)
    (folder / 'left.png').write_bytes(b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', header)
                                     + png_chunk(b'IDAT', zlib.compress(bytes(48001))) + png_chunk(b'IEND', b''))
    panorama = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert panorama.returncode != 0 and 'Image aspect ratio exceeds' in panorama.stderr, panorama.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', required=True, type=Path)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--projector', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--expand-q8', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        rows = []
        question = {'type': 'choice', 'instructions': 'Is the red circle on the left or right side of the image?',
                    'criteria': {'left': None, 'right': None}}
        request = {'state': 'Answer using the visible image.\n<image:bench>', 'questions': {'side': question}}
        for side, center in [('left', 100), ('right', 284)]:
            image = f'{side}.png'
            write_image(folder / image, center)
            rows.append({'id': side, 'image': image, 'request': request})
        requests = folder / 'requests.jsonl'
        requests.write_text('\n'.join(map(json.dumps, rows)) + '\n')
        default = run(args, folder, requests, 0)
        small_chunks = run(args, folder, requests, 16)
        for first, second in zip(default, small_chunks):
            p = first['answers']['side']['probabilities']
            q = second['answers']['side']['probabilities']
            assert max(abs(p[label] - q[label]) for label in p) <= 0.001, (first, second)
        check_projector_only(args, folder, requests)
    print('QEV image probe matched both image labels across the default and 16-token prefill chunks.')


if __name__ == '__main__':
    main()
