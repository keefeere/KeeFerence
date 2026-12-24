"""Serial GPU smoke: unchanged image reuses KV; replacement reuses only prior text."""
import argparse
import base64
import json
import struct
import urllib.request
import zlib

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('url', help='Isolated Chat Completions endpoint')
a = p.parse_args()


def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def request(color, other=False):
    n = 128
    pixel = {'red': b'\xff\0\0', 'green': b'\0\xff\0', 'blue': b'\0\0\xff'}[color]
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', n, n, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress((b'\0' + pixel * n) * n)) + chunk(b'IEND', b''))
    pre = (' quartz flame octopus beam reed sun lane moth field dune' if other else
           ' copper seed coral bridge cedar moon road bird grove hill') * 450
    post = ' garden bird forest twig creek river mountain' * 280
    content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}},
               {'type': 'text', 'text': 'Ignore filler: ' + post + ' What color is the image? Reply with one word.'}]
    body = dict(model='inkling-2-mini-xq', temperature=0, max_tokens=128, reasoning_effort=0,
                messages=[{'role': 'system', 'content': 'Ignore padding: ' + pre}, {'role': 'user', 'content': content}])
    req = urllib.request.Request(a.url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=90) as response:
        result = json.load(response)
    reused = result['timings']['cache_n']
    total = result['usage']['prompt_tokens']
    output = result['choices'][0]['message']['content'].lower()
    print(color, reused, total, output, flush=True)
    assert color in output, result
    return reused, total


cold = request('red')
request('green', other=True)
parked = request('red')
resident = request('red')
changed = request('blue')
assert cold[0] == 0
assert parked[0] >= parked[1] - 2 and resident[0] >= resident[1] - 2, (parked, resident)
assert 4096 <= changed[0] < parked[0] - 1000, (parked, changed)
