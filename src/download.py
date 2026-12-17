"""Download the raw IBM AML files from Kaggle (public, no account needed).

Usage: python -m src.download
"""

import shutil
import urllib.request
import zipfile
from pathlib import Path

from src import config

API_URL = "https://www.kaggle.com/api/v1/datasets/download"


def download_file(name: str, dest: Path) -> None:
    """Fetch one dataset file, skipping it if it is already present."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"{dest.name}: already downloaded")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    print(f"{dest.name}: downloading...")
    with urllib.request.urlopen(f"{API_URL}/{config.KAGGLE_DATASET}/{name}") as response:
        expected = response.headers.get("Content-Length")
        with open(partial, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)

    size = partial.stat().st_size
    if expected is not None and size != int(expected):
        raise OSError(f"{name}: got {size} bytes, expected {expected}")

    # Kaggle serves some files zipped, depending on their size.
    if zipfile.is_zipfile(partial):
        with zipfile.ZipFile(partial) as archive:
            with archive.open(name) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
        partial.unlink()
    else:
        partial.replace(dest)
    print(f"{dest.name}: {dest.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    for path in (config.TRANSACTIONS_CSV, config.PATTERNS_TXT):
        download_file(path.name, path)


if __name__ == "__main__":
    main()
