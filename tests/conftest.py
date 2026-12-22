import pytest

from fixtures.make_dbs import make_bird_root, make_fixture_db, make_spider_root


@pytest.fixture
def db(tmp_path):
    return make_fixture_db(tmp_path / "fixture.sqlite")


@pytest.fixture
def spider_root(tmp_path):
    return make_spider_root(tmp_path / "spider")


@pytest.fixture
def bird_root(tmp_path):
    return make_bird_root(tmp_path / "bird_dev")
