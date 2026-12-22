import pytest

from sqlscale.data import load_bird_dev, load_spider
from sqlscale.data.download import find_root, prepare_bird_dev, prepare_spider, summarize
from fixtures.make_dbs import make_bird_root, make_spider_root, zip_folder


def test_prepare_spider_skips_test_db_and_macosx(tmp_path):
    src = make_spider_root(tmp_path / "src")
    (src / "test_database" / "x").mkdir(parents=True)
    (src / "test_database" / "x" / "x.sqlite").write_bytes(b"")
    zip_path = zip_folder(src, tmp_path / "spider_data.zip", "spider_data", {"__MACOSX/spider_data/._dev.json": b"junk"})

    dest = prepare_spider(zip_path, tmp_path / "work", tmp_path / "drive" / "spider")
    assert not (dest / "test_database").exists()
    assert len(load_spider(dest, "dev")) == 3
    assert len(load_spider(dest, "train")) == 3


def test_prepare_bird_unpacks_inner_zip(tmp_path):
    src = make_bird_root(tmp_path / "src")
    inner = zip_folder(src / "dev_databases", tmp_path / "dev_databases.zip", "dev_databases")
    outer_dir = tmp_path / "outer"
    outer_dir.mkdir()
    (outer_dir / "dev.json").write_text((src / "dev.json").read_text())
    (outer_dir / "dev_databases.zip").write_bytes(inner.read_bytes())
    zip_path = zip_folder(outer_dir, tmp_path / "dev.zip", "dev_20240627")

    dest = prepare_bird_dev(zip_path, tmp_path / "work", tmp_path / "drive" / "bird_dev")
    assert not (dest / "dev_databases.zip").exists()
    bird = load_bird_dev(dest)
    assert len(bird) == 3 and all(e.db_path.exists() for e in bird)


def test_find_root_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_root(tmp_path, ("dev.json",))


def test_summarize(spider_root, bird_root):
    s = summarize(spider_root, bird_root)
    assert s == {
        "spider_train": 3,
        "spider_dev": 3,
        "bird_dev": 3,
        "spider_dev_dbs": 1,
        "bird_dev_dbs": 1,
        "missing_db_files": 0,
    }
