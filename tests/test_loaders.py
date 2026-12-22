import pytest

from sqlscale.data import Example, load_bird_dev, load_spider
from sqlscale.data.hardness import spider_hardness
from fixtures.make_dbs import SQL_EASY, SQL_EXTRA, SQL_HARD, SQL_MEDIUM

SPIDER_LABELS = {"easy", "medium", "hard", "extra"}


def test_spider_dev(spider_root):
    dev = load_spider(spider_root, "dev")
    assert len(dev) == 3
    assert [e.id for e in dev] == ["spider-dev-0", "spider-dev-1", "spider-dev-2"]
    assert all(isinstance(e, Example) and e.benchmark == "spider" for e in dev)
    assert all(e.db_path.exists() for e in dev)
    assert all(e.difficulty in SPIDER_LABELS for e in dev)
    assert all(e.evidence is None for e in dev)
    assert [e.difficulty for e in dev] == ["easy", "hard", "extra"]


def test_spider_train_joins_both_files(spider_root):
    train = load_spider(spider_root, "train")
    assert len(train) == 3
    assert [e.id for e in train] == ["spider-train-0", "spider-train-1", "spider-train-2"]
    assert train[2].question == "How many singers?"  # the train_others row comes last
    assert all(e.db_path.exists() for e in train)


def test_spider_unknown_split(spider_root):
    with pytest.raises(ValueError):
        load_spider(spider_root, "test")


def test_bird_dev(bird_root):
    bird = load_bird_dev(bird_root)
    assert len(bird) == 3
    assert [e.id for e in bird] == ["bird-dev-0", "bird-dev-1", "bird-dev-7"]
    assert all(e.benchmark == "bird" and e.db_path.exists() for e in bird)
    assert [e.difficulty for e in bird] == ["simple", "moderate", "challenging"]
    assert bird[0].evidence and bird[1].evidence
    assert bird[2].evidence is None  # empty hint becomes None, never ""


def test_example_is_frozen(spider_root):
    ex = load_spider(spider_root, "dev")[0]
    with pytest.raises(AttributeError):
        ex.question = "changed"


@pytest.mark.parametrize(
    "sql, label",
    [(SQL_EASY, "easy"), (SQL_MEDIUM, "medium"), (SQL_HARD, "hard"), (SQL_EXTRA, "extra")],
)
def test_spider_hardness(sql, label):
    assert spider_hardness(sql) == label
