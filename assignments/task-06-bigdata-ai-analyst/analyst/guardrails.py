"""
SQL guardrails: validate LLM-generated SQL before it ever touches Spark.

LLM output is untrusted input. Even though this is "just" a local analytics
tool, we treat generated SQL the same way we'd treat user input to a web app:
whitelist, don't blacklist, and fail closed.

Rules enforced by validate_sql():
  1. Exactly one statement — no `;`-chained statements.
  2. The statement must be a SELECT (or a SELECT wrapped in parentheses /
     a WITH ... SELECT CTE). Any DDL/DML keyword (DROP, INSERT, UPDATE,
     DELETE, ALTER, CREATE, TRUNCATE, GRANT, REVOKE, MERGE, REPLACE) anywhere
     in the statement is rejected outright, even if it appears to be "inside"
     a SELECT (e.g. a subquery trying to smuggle a DROP is still rejected —
     we don't need it to be valid SQL to reject it, we just need one keyword
     match).
  3. The query may only reference the `orders` table/view. Any other
     identifier following FROM/JOIN is rejected.
  4. If the query has no LIMIT clause, one is auto-appended (LIMIT 50) rather
     than rejecting the query outright — this keeps the agent's queries fast
     and the tool output small without making the agent re-generate SQL for
     something we can just fix ourselves. If a LIMIT is already present, it's
     capped at 50 by removing it, if larger.

validate_sql() returns a (is_valid, cleaned_query_or_error) tuple:
  - (True, safe_sql_string_ready_to_run)   on success
  - (False, human_readable_reason)         on rejection
"""

import re

ALLOWED_TABLE = "orders"

# Keywords that indicate DDL/DML/administrative statements. Checked as whole
# words (with \b) so we don't false-positive on things like "CREATED_AT".
FORBIDDEN_KEYWORDS = [
    "DROP", "INSERT", "UPDATE", "DELETE", "ALTER", "CREATE", "TRUNCATE",
    "GRANT", "REVOKE", "MERGE", "REPLACE", "ATTACH", "DETACH", "VACUUM",
    "CALL", "EXEC", "EXECUTE", "COPY", "LOAD",
]
FORBIDDEN_PATTERN = re.compile(
    r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE
)

# A query must start with SELECT or WITH (CTE) once comments/whitespace are
# stripped and any wrapping parentheses are removed.
LEADING_SELECT_PATTERN = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)

# Find every table reference following FROM or JOIN.
TABLE_REF_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_\.]*)", re.IGNORECASE
)

LIMIT_PATTERN = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.IGNORECASE)

DEFAULT_LIMIT = 50


def _strip_sql_comments(query: str) -> str:
    """Remove -- line comments and /* */ block comments."""
    query = re.sub(r"--.*?(\n|$)", " ", query)
    query = re.sub(r"/\*.*?\*/", " ", query, flags=re.DOTALL)
    return query


def validate_sql(query: str):
    """
    Validate an LLM-generated SQL string.

    Returns (True, safe_query) if the query is acceptable to run (with a
    LIMIT enforced), or (False, reason) if it must be rejected.
    """
    if query is None or not query.strip():
        return False, "Empty query."

    original = query
    cleaned = _strip_sql_comments(query).strip()

    # Rule 1: no `;`-chained statements. A single trailing semicolon is fine
    # and gets stripped; anything else with a semicolon is multiple statements.
    no_trailing = cleaned.rstrip().rstrip(";").strip()
    if ";" in no_trailing:
        return False, "Multiple statements are not allowed (found ';' inside the query)."
    cleaned = no_trailing

    # Rule 2: forbidden keywords anywhere in the query.
    match = FORBIDDEN_PATTERN.search(cleaned)
    if match:
        return False, f"Statement type '{match.group(1).upper()}' is not allowed. Only SELECT queries may run."

    # Rule 2b: must start with SELECT (optionally wrapped in one layer of
    # parens) or a WITH ... CTE.
    unwrapped = cleaned
    if unwrapped.startswith("(") and unwrapped.endswith(")"):
        unwrapped = unwrapped[1:-1].strip()
    if not LEADING_SELECT_PATTERN.match(unwrapped):
        return False, "Only a single SELECT statement (optionally a WITH ... SELECT CTE) is allowed."

    # Rule 3: only the `orders` table may be referenced.
    tables = {t.split(".")[-1].lower() for t in TABLE_REF_PATTERN.findall(cleaned)}
    disallowed = tables - {ALLOWED_TABLE}
    if disallowed:
        return False, f"Query references disallowed table(s): {', '.join(sorted(disallowed))}. Only '{ALLOWED_TABLE}' is queryable."
    if not tables:
        return False, f"Query must select FROM the '{ALLOWED_TABLE}' table."

    # Rule 4: enforce a LIMIT of at most DEFAULT_LIMIT.
    limit_match = LIMIT_PATTERN.search(cleaned)
    if limit_match:
        existing_limit = int(limit_match.group(1))
        if existing_limit > DEFAULT_LIMIT:
            cleaned = LIMIT_PATTERN.sub(f"LIMIT {DEFAULT_LIMIT}", cleaned)
    else:
        cleaned = f"{cleaned} LIMIT {DEFAULT_LIMIT}"

    return True, cleaned
