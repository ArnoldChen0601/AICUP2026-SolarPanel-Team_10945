"""Download the public pretrained weights of the pipeline into inputs/pretrained/ or $SOLARPANEL_PRETRAINED."""
from __future__ import annotations

import argparse
import http.client
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarpanel.common.paths import PRETRAINED_ROOT, YOLO_INIT_SHA256, file_sha256  # noqa: E402

ULTRALYTICS = 'https://github.com/ultralytics/assets/releases/download/v8.4.0'
TORCHVISION = 'https://download.pytorch.org/models'
HUGGINGFACE = 'https://huggingface.co'
DINOV2 = ('facebook/dinov2-small', 'ed25f3a31f01632728cabb09d1542f84ab7b0056')
BERT = ('google-bert/bert-base-chinese', '8f23c25b06e129b6c986331a13d8d025a92cf0ea')
TIMEOUT, RETRIES, FIRST_WAIT = 60, 3, 5  # s without data before a try fails, retries, s before the first retry

# (path under PRETRAINED_ROOT, URL, SHA-256, or None for a configuration file)
REQUIRED = [
    ('yolo26m-seg.pt', f'{ULTRALYTICS}/yolo26m-seg.pt', YOLO_INIT_SHA256),
    ('yolo26n.pt', f'{ULTRALYTICS}/yolo26n.pt',
     '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'),
    ('torchvision/checkpoints/resnet50-11ad3fa6.pth', f'{TORCHVISION}/resnet50-11ad3fa6.pth',
     '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'),
    *[(f'dinov2-small-ed25f3a/{name}', f'{HUGGINGFACE}/{DINOV2[0]}/resolve/{DINOV2[1]}/{name}', digest)
      for name, digest in [('config.json', None), ('preprocessor_config.json', None),
                           ('model.safetensors', 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1')]],
    *[(f'bert-base-chinese/{name}', f'{HUGGINGFACE}/{BERT[0]}/resolve/{BERT[1]}/{name}', digest)
      for name, digest in [('config.json', None), ('tokenizer_config.json', None), ('tokenizer.json', None),
                           ('vocab.txt', None),
                           ('model.safetensors', '3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3')]],
]


def download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=TIMEOUT) as response, open(destination, 'wb') as handle:
        shutil.copyfileobj(response, handle, length=1 << 20)
        announced = response.headers.get('Content-Length')
        if announced is not None and handle.tell() != int(announced):  # http.client accepts a body cut short
            raise OSError(f'incomplete download: {handle.tell()} of {announced} bytes')


def fetch(relative: str, url: str, expected: str | None, root: Path) -> None:
    """Download ``url`` to ``root/relative`` unless a valid file (SHA-256 ``expected``, if given) is there."""
    target = root / relative
    if target.is_file() and (expected is None or file_sha256(target) == expected):
        print(f'ok        {relative}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f'download  {relative}', flush=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        partial = Path(handle.name)
    try:
        for attempt in range(RETRIES + 1):
            try:
                download(url, partial)
                break
            except (OSError, http.client.HTTPException) as error:
                client_error = (isinstance(error, urllib.error.HTTPError)
                                and error.code < 500 and error.code not in (408, 429))
                if client_error or attempt == RETRIES:
                    raise SystemExit(f'Download of {relative} failed: {error} (from {url})')
                wait = FIRST_WAIT * 2 ** attempt
                print(f'retry     {relative} in {wait} s: {error}', flush=True)
                time.sleep(wait)
        if expected is not None and file_sha256(partial) != expected:
            raise SystemExit(f'Checksum mismatch for {relative} (from {url})')
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    root = PRETRAINED_ROOT
    for relative, url, expected in REQUIRED:
        fetch(relative, url, expected, root)
    print(f'Pretrained weights are ready in {root}')


if __name__ == '__main__':
    main()
