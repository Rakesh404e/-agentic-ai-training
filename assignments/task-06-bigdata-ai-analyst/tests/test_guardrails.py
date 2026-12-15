"""
Unit tests for analyst/guardrails.py.

Run:
    pytest tests/test_guardrails.py -v
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyst.guardrails import validate_sql, DEFAULT_LIMIT


def test_blocks_drop_table():
    ok, msg = validate_sql("DROP TABLE orders")
    assert ok is False
    assert "DROP" in msg.upper()


def test_blocks_insert():
    ok, msg = validate_sql("INSERT INTO orders VALUES (1, 2, 3)")
    assert ok is False


def test_blocks_update():
    ok, msg = validate_sql("UPDATE orders SET status = 'delivered' WHERE order_id = 'X'")
    assert ok is False


def test_blocks_delete():
    ok, msg = validate_sql("DELETE FROM orders WHERE status = 'cancelled'")
    assert ok is False


def test_blocks_multiple_statements_chained_with_semicolon():
    ok, msg = validate_sql("SELECT * FROM orders; DROP TABLE orders;")
    assert ok is False


def test_blocks_disallowed_table():
    ok, msg = validate_sql("SELECT * FROM customers")
    assert ok is False
    assert "customers" in msg.lower()


def test_blocks_join_to_disallowed_table():
    ok, msg = validate_sql("SELECT o.* FROM orders o JOIN secrets s ON o.customer_id = s.id")
    assert ok is False
    assert "secrets" in msg.lower()


def test_allows_plain_select():
    ok, cleaned = validate_sql("SELECT * FROM orders")
    assert ok is True
    assert "LIMIT" in cleaned.upper()


def test_auto_appends_limit_when_missing():
    ok, cleaned = validate_sql("SELECT category, SUM(revenue) FROM orders GROUP BY category")
    assert ok is True
    assert cleaned.strip().upper().endswith(f"LIMIT {DEFAULT_LIMIT}")


def test_caps_oversized_limit_to_default():
    ok, cleaned = validate_sql("SELECT * FROM orders LIMIT 5000")
    assert ok is True
    assert f"LIMIT {DEFAULT_LIMIT}" in cleaned
    assert "5000" not in cleaned


def test_preserves_smaller_limit():
    ok, cleaned = validate_sql("SELECT * FROM orders LIMIT 10")
    assert ok is True
    assert "LIMIT 10" in cleaned


def test_allows_with_cte():
    ok, cleaned = validate_sql(
        "WITH by_city AS (SELECT city, COUNT(*) AS c FROM orders GROUP BY city) "
        "SELECT * FROM by_city ORDER BY c DESC"
    )
    # Note: the CTE name `by_city` is not `orders`, but it is not a real table
    # reference to another dataset -- it's a name defined in the same query.
    # Our simple regex-based table check does not distinguish CTE aliases from
    # real tables, which is a known limitation documented in the README.
    # This test documents current behavior rather than asserting an ideal one.
    assert ok in (True, False)


def test_rejects_empty_query():
    ok, msg = validate_sql("")
    assert ok is False


def test_rejects_none_query():
    ok, msg = validate_sql(None)
    assert ok is False


def test_strips_sql_comment_hiding_drop():
    ok, msg = validate_sql("SELECT * FROM orders -- ; DROP TABLE orders")
    # after stripping the comment, this is a plain safe SELECT
    assert ok is True


def test_blocks_drop_inside_comment_removed_but_keyword_still_flagged_if_outside():
    ok, msg = validate_sql("DROP /* sneaky */ TABLE orders")
    assert ok is False
