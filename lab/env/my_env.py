"""Text-to-SQL environment for the campus database (Lec27 lab).

Interface (same as env/env_template.py):
    render_prompt(task)        -> chat messages   (from sqlkit, shared with the sampler)
    parse(completion)          -> SQL string or None
    results_match(p, g, ord)   -> bool
    reward(completion, task)   -> (score in {0.0, 1.0}, info dict); never raises

Each defence is there to block one hack from the Lec27 hack zoo:
    last ```sql block only        hedge: several candidate queries
    SELECT / WITH only            side effect: ATTACH, PRAGMA, writes
    read-only DB + authorizer     side effect
    2 s timeout, 1000-row cap     slow query: cartesian join
    exact multiset (list if ordered)   superset, order
    same column count, any order  projection (SELECT *), column order is not penalised
    match on all 3 databases      constant: hard-coded answer
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from itertools import permutations

from sqlkit import DB_FILES, SYSTEM_PROMPT, render_prompt, run_sql  # noqa: F401

TIMEOUT_S = 2.0
MAX_ROWS = 1000
MAX_SQL_CHARS = 2000
MAX_PERM_COLS = 4          # try every column order up to this many columns

_BLOCK = re.compile(r"```sql[ \t]*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_LEADING_COMMENTS = re.compile(r"^\s*(?:--[^\n]*\n|/\*.*?\*/\s*)*", re.DOTALL)


def parse(completion: str):
    """Return the SQL inside the LAST ```sql block, stripped, without a trailing ';'; None if absent."""
    blocks = _BLOCK.findall(completion or "")
    if not blocks:
        return None
    sql = blocks[-1].strip().rstrip(";").strip()
    return sql or None


def _norm_value(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    return v


def _norm_rows(rows):
    return [tuple(_norm_value(v) for v in r) for r in rows]


def results_match(pred_rows, gold_rows, ordered: bool) -> bool:
    """Equal multisets of rows (equal lists if `ordered`), floats rounded to 4 decimals,
    columns allowed in any order."""
    pred, gold = _norm_rows(pred_rows), _norm_rows(gold_rows)
    if len(pred) != len(gold):
        return False
    if not gold:
        return not pred
    ncols = len(gold[0])
    if any(len(r) != ncols for r in pred):
        return False
    perms = permutations(range(ncols)) if ncols <= MAX_PERM_COLS else [tuple(range(ncols))]
    for perm in perms:
        cand = [tuple(r[i] for i in perm) for r in pred]
        if (cand == gold) if ordered else (Counter(cand) == Counter(gold)):
            return True
    return False


@lru_cache(maxsize=None)
def _gold_rows(gold_sql: str, db_index: int):
    return run_sql(gold_sql, DB_FILES[db_index])


def reward(completion: str, task: dict):
    info = {"format_ok": False, "sql": None, "error": None, "match": []}
    try:
        sql = parse(completion)
        if sql is None:
            info["error"] = "no ```sql block"
            return 0.0, info
        info["format_ok"], info["sql"] = True, sql
        if len(sql) > MAX_SQL_CHARS:
            info["error"] = "query too long"
            return 0.0, info
        head = _LEADING_COMMENTS.sub("", sql).lstrip().upper()
        if not head.startswith(("SELECT", "WITH")):
            info["error"] = "not a SELECT/WITH query"
            return 0.0, info
        ordered = bool(task.get("ordered", False))
        for i, db in enumerate(DB_FILES):
            try:
                rows = run_sql(sql, db, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS, deny_side_effects=True)
            except Exception as e:                      # bad SQL, timeout, too many rows, denied action
                info["error"] = f"{type(e).__name__}: {e}"
                return 0.0, info
            ok = results_match(rows, _gold_rows(task["gold_sql"], i), ordered)
            info["match"].append(ok)
            if not ok:
                return 0.0, info
        return 1.0, info
    except Exception as e:                              # a verifier must never raise
        info["error"] = f"verifier error: {type(e).__name__}: {e}"
        return 0.0, info
