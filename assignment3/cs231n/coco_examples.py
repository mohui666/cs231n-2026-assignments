"""Display actual COCO images, with a text fallback for retired image URLs."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from textwrap import fill
from urllib.error import URLError
from urllib.request import Request, urlopen
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .coco_utils import decode_captions


CACHE_DIR = Path(__file__).resolve().parent / 'notebook_images' / 'coco_examples'


def _cached_photo(url):
    return CACHE_DIR / (sha256(url.encode()).hexdigest()[:24] + '.jpg')


@lru_cache(maxsize=32)
def _image(url):
    cached = _cached_photo(url)
    if cached.is_file():
        with Image.open(cached) as image:
            return image.convert('RGB')
    if url.startswith('http://'):
        url = 'https://' + url[len('http://'):]
    request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urlopen(request, timeout=5) as response:
            with Image.open(BytesIO(response.read())) as image:
                return image.convert('RGB')
    except (OSError, URLError, ValueError):
        return None


def caption_examples(data, split, count, seed, model=None):
    """Select real examples and keep each reference paired with its own image."""
    rng = np.random.default_rng(seed)
    caption_count = len(data[f'{split}_captions'])
    choices = rng.choice(caption_count, size=min(20, caption_count), replace=False)
    examples, pending, seen = [], [], set()
    candidates = []
    for row in choices:
        image_index = data[f'{split}_image_idxs'][row]
        if image_index in seen:
            continue
        seen.add(image_index)
        url = str(data[f'{split}_urls'][image_index])
        candidates.append((row, image_index, url))

    # Use archived exact-match images first. Each cache key is derived from its original URL.
    candidates.sort(key=lambda entry: not _cached_photo(entry[2]).is_file())
    for row, image_index, url in candidates:
        picture = _image(url)
        example = (row, image_index, picture)
        if picture is None:
            pending.append(example)
        else:
            examples.append(example)
        if len(examples) == count:
            break
    examples.extend(pending[:max(0, count - len(examples))])
    fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 4.2), squeeze=False,
                             layout='constrained')
    for ax, (row, image_index, picture) in zip(axes[0], examples):
        reference = decode_captions(data[f'{split}_captions'][row], data['idx_to_word'])
        label = f'Reference: {reference}'
        if model is not None:
            features = data[f'{split}_features'][[image_index]]
            tokens = model.sample(features)
            if hasattr(tokens, "detach"):
                tokens = tokens.detach().cpu().numpy()
            tokens = tokens[0]
            prediction = decode_captions(tokens, data['idx_to_word'])
            print(f'{split} / image row {image_index} | pred: {prediction}\n  reference: {reference}')
            label = f'Predicted: {prediction}\n{label}'
        if picture is None:
            ax.text(0.5, 0.5, 'Image URL unavailable', transform=ax.transAxes, ha='center')
        else:
            ax.imshow(picture)
        ax.set_title('\n'.join(fill(line, 39) for line in label.splitlines()), fontsize=9)
        ax.axis('off')
    fig.suptitle(f'COCO {split} split')
    plt.show()
    print(f'COCO {split}: {sum(image is not None for _, _, image in examples)}/{len(examples)} images displayed.')
