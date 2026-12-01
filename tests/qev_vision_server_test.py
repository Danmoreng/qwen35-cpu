#!/usr/bin/env python3
"""Exercise Qev image Decisions with the original Q8_0 projector and a native Qev model."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import zlib

from PIL import Image, ImageDraw, PngImagePlugin

from qev_vision_probe_test import png_chunk, write_image


QUESTION = {
    'type': 'choice', 'instructions': 'Is the red circle on the left or right side of the image?',
    'criteria': {'left': None, 'right': None},
}
STATE = 'Answer using the visible image.\n<image:bench>'
TEXT_REQUEST = {'state': 'The red circle is on the left.', 'questions': {'side': QUESTION}}
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def image_url(data, mime='image/png'):
    return f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')


def image_request(url, state=STATE, **kwargs):
    return {'state': state, 'images': [url], 'questions': {'side': QUESTION}, **kwargs}


def large_image(path, side, size=(3840, 2160)):
    image = Image.new('RGB', size, 'white')
    width, height = size
    x = width // 4 if side == 'left' else width * 3 // 4
    y, radius = height // 2, min(size) // 5
    ImageDraw.Draw(image).ellipse((x - radius, y - radius, x + radius, y + radius), fill='red')
    if path.suffix == '.png':
        meta = PngImagePlugin.PngInfo()
        meta.add_text('Comment', 'x' * 280_000)
        image.save(path, pnginfo=meta)
        assert path.stat().st_size > 256 * 1024
    else:
        image.save(path, quality=92)


def call(port, body=None, path='/v1/systemone', token=True, chunked=False):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer vision-test'
    data = None if body is None else json.dumps(body).encode()
    payload = (data[i:i + 8192] for i in range(0, len(data), 8192)) if chunked else data
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    try:
        conn.request('GET' if body is None else 'POST', path, body=payload, headers=headers,
                     encode_chunked=chunked)
        response = conn.getresponse()
        data = response.read()
        return response.status, json.loads(data) if data else None
    finally:
        conn.close()


def probe_baseline(args, folder):
    path = folder / 'requests.jsonl'
    path.write_text(''.join(json.dumps({'id': side, 'image': f'{side}.png',
                                        'request': {'state': STATE, 'questions': {'side': QUESTION}}}) + '\n'
                            for side in ('left', 'right')))
    from_cli = subprocess.run([str(args.probe), str(args.model_dir), str(args.projector), str(path),
                               str(folder), str(args.threads), '16', '196', '--expand-q8'],
                              check=True, capture_output=True, text=True, timeout=60)
    return {row['id']: row for row in map(json.loads, from_cli.stdout.splitlines())}


def check_server(args, folder, parity):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [str(args.server), '--model-dir', str(args.model_dir), '--port', str(port),
               '--threads', str(args.threads), '--vision-threads', str(args.threads),
               '--max-context', '4096', '--residents', '4', '--batch-width', '1',
               '--prefill-requests', '4', '--prefill-chunk', '16',
               '--vision-sidecar', str(args.projector)]
    with (folder / 'server.log').open('w+') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log,
                                   env={**os.environ, 'QWEN35_API_KEY': 'vision-test'})
        try:
            for _ in range(300):
                assert process.poll() is None, 'Vision server exited at startup'
                try:
                    if call(port, path='/health')[0] == 200:
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise AssertionError('Vision server readiness deadline')
            text_status, text = call(port, TEXT_REQUEST)
            assert text_status == 200 and 'image' not in text, text
            assert call(port, image_request('bad'), token=False)[0] == 401

            urls = {side: image_url((folder / f'{side}.png').read_bytes()) for side in ('left', 'right')}
            for side, url in urls.items():
                status, result = call(port, image_request(url))
                assert status == 200, result
                assert result['image'] == {'width': 384, 'height': 224, 'tokens': 84, 'cached': False}, result
                expected = parity[side]
                assert result['usage'] == {'input_tokens': expected['input_tokens'], 'output_tokens': 0}
                answer = result['answers']['side']
                assert answer['choice'] == expected['answers']['side']['choice'] == side, result
                assert all(abs(p - expected['answers']['side']['probabilities'][key]) <= .001
                           for key, p in answer['probabilities'].items()), result
                assert result['cache']['read_tokens'] == 0

            def cache_hit(side):
                status, result = call(port, image_request(urls[side], state='Answer using the visible image.'))
                assert status == 200 and result['image']['cached'] and result['answers']['side']['choice'] == side, result
                assert result['cache']['read_tokens'] >= 84, result
            with ThreadPoolExecutor(3) as pool:
                concurrent = [pool.submit(cache_hit, side) for side in ('left', 'right')]
                plain = pool.submit(call, port, TEXT_REQUEST)
                for future in concurrent:
                    future.result()
                status, repeated = plain.result()
                assert status == 200 and repeated['answers'] == text['answers']

            for side, extension, mime in [('left', 'png', 'image/png'), ('right', 'jpg', 'image/jpeg')]:
                path = folder / f'large-{side}.{extension}'
                large_image(path, side)
                url = image_url(path.read_bytes(), mime)
                additional = {'side': QUESTION, 'yes': {'type': 'noul', 'instructions': 'Is there a red circle?'}}
                status, result = call(port, image_request(url, questions=additional), chunked=extension == 'png')
                assert status == 200 and result['answers']['side']['choice'] == side, result
                assert result['answers']['yes']['noul'] > .5, result
                assert result['image'] == {'width': 576, 'height': 320, 'tokens': 180, 'cached': False}, result
                assert result['cache']['read_tokens'] >= 180, result
                print(f'3840 × 2160 {extension.upper()} upload encoded at 576 × 320 / 180 tokens')
                status, cached = call(port, image_request(url, questions=additional))
                assert status == 200 and cached['image']['cached'] and cached['answers'] == result['answers']
                assert cached['cache']['read_tokens'] >= 360, cached
                followup = {'shape': {'type': 'choice', 'instructions': 'What color is the circle?',
                                      'criteria': {'red': None, 'blue': None}}}
                status, reused = call(port, image_request(url, questions=followup))
                assert status == 200 and reused['image']['cached'] and reused['answers']['shape']['choice'] == 'red', reused
                assert reused['cache']['read_tokens'] >= 180, reused

            square = folder / 'square.jpg'
            large_image(square, 'right', size=(4000, 4000))
            status, result = call(port, image_request(image_url(square.read_bytes(), 'image/jpeg')))
            assert status == 200 and result['answers']['side']['choice'] == 'right', result
            assert result['image'] == {'width': 448, 'height': 448, 'tokens': 196, 'cached': False}, result
            print('4000 × 4000 JPEG upload encoded at 448 × 448 / 196 tokens')

            too_many_pixels = PNG_MAGIC + png_chunk(b'IHDR', struct.pack('>IIBBBBB', 5000, 5000, 8, 2, 0, 0, 0))
            too_many_pixels += png_chunk(b'IDAT', zlib.compress(b'\0')) + png_chunk(b'IEND', b'')
            for request in [
                image_request('https://example.com/image.png'),
                image_request('data:image/png;base64,BD=='),
                image_request(image_url(PNG_MAGIC + b'broken')),
                image_request(image_url(too_many_pixels)),
                image_request(urls['left'], encoding='joint'),
                image_request(urls['left'], state='<image:a> <image:b>'),
                {**image_request(urls['left']), 'images': list(urls.values())},
            ]:
                status, result = call(port, request)
                assert status == 400, (status, result)
            large_body = image_url(PNG_MAGIC.ljust(3 * 1024 * 1024 + 1, b'\0'))
            assert call(port, image_request(large_body))[0] == 413
            assert call(port, {**TEXT_REQUEST, 'state': 'x' * (256 * 1024)})[0] == 413
            assert call(port, TEXT_REQUEST)[0] == 200
        except Exception:
            log.seek(0)
            print(log.read()[-6000:])
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('server', 'probe', 'model-dir', 'projector'):
        parser.add_argument('--' + arg, required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        write_image(folder / 'left.png', 100)
        write_image(folder / 'right.png', 284)
        check_server(args, folder, probe_baseline(args, folder))
    print('QEV HTTP image Decisions, mixed traffic, resizing and upload limits passed.')


if __name__ == '__main__':
    main()
