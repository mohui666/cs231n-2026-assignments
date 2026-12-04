"""Load Meta's official DINO ViT-S/8 locally with pinned source and weights."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import torch


DINO_COMMIT = '7c446df5b9f45747937fb0d72314eb9f7b66930a'
DINO_ARCHIVE_SHA256 = '3c65181860269457eed8367f313a5a6d695951dd985750a940722de2175a05ff'
DINO_WEIGHTS_SHA256 = '55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e'
DINO_WEIGHTS_URL = (
    'https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth'
)
SOURCE_FILES = ('hubconf.py', 'vision_transformer.py', 'utils.py', 'LICENSE')


def download_verified(url, destination, expected_sha256):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        with urlopen(url, timeout=60) as response:
            copyfileobj(response, temporary, length=1024 * 1024)
    checksum = sha256()
    with staging.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    if checksum.hexdigest() != expected_sha256:
        staging.unlink()
        raise IOError(f'Unexpected SHA-256 for {url}')
    staging.replace(destination)


def load_dino_vits8(device, model_dir='pretrained_model'):
    model_dir = Path(model_dir)
    local_source = model_dir / 'dino_source'
    if not all((local_source / name).is_file() for name in SOURCE_FILES):
        archive = model_dir / f'dino-{DINO_COMMIT}.zip'
        if not archive.is_file():
            download_verified(
                f'https://codeload.github.com/facebookresearch/dino/zip/{DINO_COMMIT}',
                archive, DINO_ARCHIVE_SHA256,
            )
        local_source.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as source:
            for name in SOURCE_FILES:
                (local_source / name).write_bytes(source.read(f'dino-{DINO_COMMIT}/{name}'))
    weights = model_dir / 'dino_deitsmall8_pretrain.pth'
    if not weights.is_file():
        download_verified(DINO_WEIGHTS_URL, weights, DINO_WEIGHTS_SHA256)
    model = torch.hub.load(str(local_source.resolve()), 'dino_vits8', source='local', pretrained=False)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'), strict=True)
    return model.eval().requires_grad_(False).to(device)
