from sqlscale.harness.compare import gold_has_order_by


def test_order_by_detection():
    assert gold_has_order_by("select a from t ORDER BY a desc")
    assert not gold_has_order_by("select a from t where b = 'order by'")
    assert not gold_has_order_by("select a from (select a from t order by a) limit 3")  # top level only


def test_order_by_more_cases():
    assert gold_has_order_by("SELECT a FROM t UNION SELECT a FROM u ORDER BY a")
    assert gold_has_order_by("select a from t order\n  by a")
    assert not gold_has_order_by('SELECT a FROM t WHERE b = "x order by y"')
    assert not gold_has_order_by("SELECT a FROM t -- order by a")
    assert not gold_has_order_by("SELECT `order by` FROM t")
    assert not gold_has_order_by("SELECT a FROM t WHERE b = 'it''s order by'")
    assert not gold_has_order_by("SELECT a FROM t WHERE c IN (SELECT c FROM u ORDER BY c LIMIT 2)")
    assert not gold_has_order_by("SELECT orders, border FROM t")
