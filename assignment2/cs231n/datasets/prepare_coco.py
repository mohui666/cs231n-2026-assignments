"""Extract the six PCA captioning data files from the official Stanford archive."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
import shutil


URL = 'https://cs231n.stanford.edu/coco_captioning.zip'
MEMBERS = {
    'coco2014_captions.h5': (42922600, 0x9923f00e),
    'coco2014_vocab.json': (24226, 0xa8304f22),
    'train2014_urls.txt': (5186859, 0xc3caea99),
    'train2014_vgg16_fc7_pca.h5': (169541728, 0x52c72bcc),
    'val2014_urls.txt': (2538571, 0xe76d3af3),
    'val2014_vgg16_fc7_pca.h5': (82954336, 0xd3205d8b),
}


def ensure_coco(archive=None):
    datasets = Path(__file__).resolve().parent
    target = datasets / 'coco_captioning'
    if all((target / name).is_file() and (target / name).stat().st_size == size
           for name, (size, _) in MEMBERS.items()):
        return target

    with TemporaryDirectory(prefix='coco-pca-', dir=datasets) as temporary:
        staging = Path(temporary)
        if archive is None:
            archive = staging / 'coco_captioning.zip'
            print('Downloading the Stanford captioning archive (about 1 GB).', flush=True)
            with urlopen(URL, timeout=60) as response, archive.open('wb') as file:
                shutil.copyfileobj(response, file, length=1024 * 1024)
        target.mkdir(exist_ok=True)
        with ZipFile(archive) as data:
            for name, (size, crc) in MEMBERS.items():
                member = data.getinfo(f'coco_captioning/{name}')
                if (member.file_size, member.CRC) != (size, crc):
                    raise ValueError(f'Unexpected archive member: {name}')
                with data.open(member) as source, (staging / name).open('wb') as file:
                    shutil.copyfileobj(source, file, length=1024 * 1024)
                (staging / name).replace(target / name)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', help='Use an existing official archive.')
    print(ensure_coco(parser.parse_args().archive))
