"""Get the official CIFAR-10 Python archive used by Assignment 1."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen


SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
URLS = (
    "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
)
BATCHES = tuple(f"data_batch_{i}" for i in range(1, 6)) + ("test_batch", "batches.meta")


def _verify(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def _download(destination):
    errors = []
    for url in URLS:
        try:
            with urlopen(url, timeout=30) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            _verify(destination)
            return
        except (OSError, URLError, ValueError) as error:
            errors.append(f"{url}: {error}")
    raise RuntimeError("CIFAR-10 download failed:\n" + "\n".join(errors))


def ensure_cifar10(archive=None):
    """Return the batch directory, downloading and extracting it if needed."""
    datasets = Path(__file__).resolve().parent
    batches = datasets / "cifar-10-batches-py"
    if all((batches / batch).is_file() for batch in BATCHES):
        return batches

    with TemporaryDirectory(prefix="cifar10-", dir=datasets) as temporary:
        staging = Path(temporary)
        if archive is None:
            archive = staging / "cifar-10-python.tar.gz"
            _download(archive)
        else:
            archive = Path(archive)
            _verify(archive)

        batches.mkdir(exist_ok=True)
        with tarfile.open(archive, "r:gz") as source:
            for batch in BATCHES:
                member = source.getmember(f"cifar-10-batches-py/{batch}")
                with source.extractfile(member) as entry, (staging / batch).open("wb") as output:
                    shutil.copyfileobj(entry, output)
                (staging / batch).replace(batches / batch)
    return batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="Use a previously downloaded archive.")
    print(ensure_cifar10(parser.parse_args().archive))
