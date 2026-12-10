"""Read-only SQL guard for anything an LLM (or a visitor) writes."""
from __future__ import annotations

import threading

import sqlglot
from sqlglot import exp

FORBIDDEN = tuple(getattr(exp, n) for n in ("Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command",
                                             "Merge", "Copy", "Pragma", "Set", "Use", "TruncateTable",
                                             "Attach", "Detach", "Install", "LoadData") if hasattr(exp, n))


class UnsafeSQL(ValueError):
    pass


def check(sql: str, allowed_tables: set[str], limit: int = 1000) -> str:
    try:
        trees = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"could not parse SQL: {e}") from e
    trees = [t for t in trees if t is not None]
    if len(trees) != 1:
        raise UnsafeSQL("exactly one statement is allowed")
    tree = trees[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQL("only SELECT queries are allowed")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN):
            raise UnsafeSQL(f"{type(node).__name__} is not allowed")
        if isinstance(node, exp.Anonymous) and node.name.lower().startswith(("read_", "glob", "httpfs")):
            raise UnsafeSQL(f"function {node.name} is not allowed")
        if type(node).__name__.lower().startswith("read") or (isinstance(node, exp.Literal) and node.is_string
                                                               and "/" in node.this and isinstance(node.parent, exp.Table)):
            raise UnsafeSQL("file access is not allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not name or name in ctes:
            continue
        if name not in {a.lower() for a in allowed_tables}:
            raise UnsafeSQL(f"table {t.name} is not allowed")
    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(limit)
    return tree.sql(dialect="duckdb")


def run(con, sql: str, allowed_tables: set[str], timeout_s: float = 10.0):
    safe = check(sql, allowed_tables)
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        return safe, con.execute(safe).df()
    finally:
        timer.cancel()
