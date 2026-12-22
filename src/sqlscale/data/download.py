"""Fetch Spider and BIRD dev and place them on Google Drive.

Run this on Colab (``notebooks/01_download.ipynb``), never on the laptop. Archives are
downloaded and unpacked on the Colab disk first (fast), then only the files we need are
copied to Drive:

* Spider: ``<data>/spider`` with the train and dev JSON files and ``database/``
  (the ``test_database/`` folder is skipped).
* BIRD dev: ``<data>/bird_dev`` with ``dev.json`` and ``dev_databases/``.

Both steps are idempotent: if the destination already looks complete, nothing is redone.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from sqlscale import paths

SPIDER_GDRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"  # official link on yale-lily.github.io/spider
BIRD_DEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"  # official link on bird-bench.github.io
DEFAULT_WORKDIR = Path("/content/sqlscale_tmp")

SPIDER_MARKERS = ("dev.json", "train_spider.json", "database")
BIRD_MARKERS = ("dev.json",)

EXPECTED = {"spider_train": 8659, "spider_dev": 1034, "bird_dev": 1534, "spider_dev_dbs": 20, "bird_dev_dbs": 11}

_SKIP = shutil.ignore_patterns("__MACOSX", "test_database", "*.zip", ".DS_Store")


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    """Unpack ``zip_path`` into ``out_dir``, skipping macOS ``__MACOSX`` metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.startswith("__MACOSX")]
        zf.extractall(out_dir, members=members)


def find_root(base: Path, markers: tuple[str, ...]) -> Path:
    """Return the shallowest folder under ``base`` that contains every name in ``markers``."""
    candidates = [base, *sorted((p for p in base.rglob("*") if p.is_dir()), key=lambda p: len(p.parts))]
    for folder in candidates:
        if "__MACOSX" in folder.parts:
            continue
        if all((folder / m).exists() for m in markers):
            return folder
    raise FileNotFoundError(f"no folder under {base} contains {markers}")


def _spider_complete(dest: Path) -> bool:
    return all((dest / m).exists() for m in SPIDER_MARKERS) and (dest / "train_others.json").exists()


def _bird_complete(dest: Path) -> bool:
    return (dest / "dev.json").exists() and (dest / "dev_databases").is_dir()


def prepare_spider(zip_path: Path, workdir: Path, dest: Path) -> Path:
    """Unpack the Spider archive and copy what we use into ``dest``."""
    unpack = workdir / "spider_unpacked"
    extract_zip(zip_path, unpack)
    root = find_root(unpack, SPIDER_MARKERS)
    shutil.copytree(root, dest, ignore=_SKIP, dirs_exist_ok=True)
    return dest


def prepare_bird_dev(zip_path: Path, workdir: Path, dest: Path) -> Path:
    """Unpack BIRD ``dev.zip`` (and its inner ``dev_databases.zip``) into ``dest``."""
    unpack = workdir / "bird_unpacked"
    extract_zip(zip_path, unpack)
    root = find_root(unpack, BIRD_MARKERS)
    inner = root / "dev_databases.zip"
    if not (root / "dev_databases").is_dir() and inner.exists():
        extract_zip(inner, root)
    if not (root / "dev_databases").is_dir():
        raise FileNotFoundError(f"dev_databases not found under {root}")
    shutil.copytree(root, dest, ignore=_SKIP, dirs_exist_ok=True)
    return dest


def download_spider(dest: Path | None = None, workdir: Path = DEFAULT_WORKDIR, force: bool = False) -> Path:
    """Download Spider from the official Google Drive link (needs ``gdown``)."""
    dest = Path(dest) if dest else paths.data_dir() / "spider"
    if _spider_complete(dest) and not force:
        print(f"Spider already in {dest}, skipping")
        return dest
    import gdown  # only needed here; installed with the [data] extra

    workdir.mkdir(parents=True, exist_ok=True)
    zip_path = workdir / "spider_data.zip"
    if not zip_path.exists():
        gdown.download(id=SPIDER_GDRIVE_ID, output=str(zip_path), quiet=False)
    return prepare_spider(zip_path, workdir, dest)


def download_bird_dev(dest: Path | None = None, workdir: Path = DEFAULT_WORKDIR, force: bool = False) -> Path:
    """Download BIRD dev from the official bird-bench link."""
    dest = Path(dest) if dest else paths.data_dir() / "bird_dev"
    if _bird_complete(dest) and not force:
        print(f"BIRD dev already in {dest}, skipping")
        return dest
    workdir.mkdir(parents=True, exist_ok=True)
    zip_path = workdir / "bird_dev.zip"
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        urllib.request.urlretrieve(BIRD_DEV_URL, tmp)
        os.replace(tmp, zip_path)
    return prepare_bird_dev(zip_path, workdir, dest)


def summarize(spider_root: Path, bird_root: Path) -> dict[str, int]:
    """Count questions and dev databases, and count missing database files."""
    from sqlscale.data import load_bird_dev, load_spider

    train = load_spider(spider_root, "train")
    dev = load_spider(spider_root, "dev")
    bird = load_bird_dev(bird_root)
    every = train + dev + bird
    return {
        "spider_train": len(train),
        "spider_dev": len(dev),
        "bird_dev": len(bird),
        "spider_dev_dbs": len({e.db_id for e in dev}),
        "bird_dev_dbs": len({e.db_id for e in bird}),
        "missing_db_files": len({e.db_path for e in every if not e.db_path.exists()}),
    }
