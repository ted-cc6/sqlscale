"""Tests for results_match (Binjie's core). Skipped until the function is promoted from the lab."""

import pytest

from sqlscale.harness import compare

if not hasattr(compare, "results_match"):
    pytest.skip("results_match not promoted yet", allow_module_level=True)

results_match = compare.results_match


def test_order_ignored_without_order_by():
    assert results_match([(1,), (2,)], [(2,), (1,)], order_matters=False)


def test_order_respected():
    assert not results_match([(1,), (2,)], [(2,), (1,)], order_matters=True)


def test_duplicates_count():
    assert not results_match([(1,)], [(1,), (1,)], order_matters=False)


def test_bird_set_rule():
    assert results_match([(1,)], [(1,), (1,)], order_matters=False, ignore_duplicates=True)


def test_empty_both():
    assert results_match([], [], order_matters=False)
