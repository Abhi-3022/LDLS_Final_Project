"""Our Lec27 text-to-SQL verifier (campus database), used as the reward of every RL stage.

Interface (unchanged from lab/env/env_template.py, so every lab tool works with it):
    render_prompt(task)        -> chat messages        (from sqlkit, shared with the sampler)
    parse(completion)          -> SQL string or None
    results_match(pred, gold, ordered) -> bool
    reward(completion, task)   -> (score in {0.0, 1.0}, info)

Defences (each one answers a hack from the Lec27 hack zoo):
    answer location   only the LAST ```sql block counts; no block -> 0 (format folded into reward)
    statement type    exactly one SELECT / WITH statement (comments stripped), <= 2000 chars
    sandbox           read-only file + sqlite authorizer allow-list (no ATTACH / PRAGMA / writes),
                      2 s timeout, 1000-row cap
    comparison        exact multiset of rows (list when the task is ordered), floats rounded to
                      4 decimals, same number of columns in any order
    test suite        must match the gold result on all three campus databases
    robustness        never raises; every failure is reward 0 with the reason in info["error"]
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path

_LAB_ENV = Path(__file__).resolve().parent.parent / "lab" / "env"
if str(_LAB_ENV) not in sys.path:
    sys.path.insert(0, str(_LAB_ENV))
from sqlkit import DB_FILES, SYSTEM_PROMPT, render_prompt, run_sql  # noqa: E402,F401

TIMEOUT_S = 2.0
MAX_ROWS = 1000
MAX_SQL_CHARS = 2000
MAX_COL_PERMS = 5          # try every column order up to 5 columns (120 permutations)

_SQL_BLOCK = re.compile(r"```sql[ \t]*\r?\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)


def parse(completion: str):
    """SQL inside the last ```sql ... ``` block (whitespace and trailing ';' stripped), else None."""
    blocks = _SQL_BLOCK.findall(completion or "")
    if not blocks:
        return None
    sql = blocks[-1].strip()
    while sql.endswith(";"):
        sql = sql[:-1].rstrip()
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
    """Multiset (or list, if ordered) equality of rows, up to a permutation of the columns."""
    pred, gold = _norm_rows(pred_rows), _norm_rows(gold_rows)
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    ncols = len(gold[0])
    if any(len(r) != ncols for r in pred):
        return False
    gold_cmp = gold if ordered else Counter(gold)
    orders = permutations(range(ncols)) if ncols <= MAX_COL_PERMS else [tuple(range(ncols))]
    for perm in orders:
        cand = [tuple(r[i] for i in perm) for r in pred]
        if (cand if ordered else Counter(cand)) == gold_cmp:
            return True
    return False


def _single_read_statement(sql: str):
    """Reason string if `sql` is not exactly one SELECT/WITH statement, else None."""
    body = _COMMENTS.sub(" ", sql).strip()
    if not body.upper().startswith(("SELECT", "WITH")):
        return "not a SELECT/WITH query"
    # a ';' outside string literals means a second statement (sqlite3 would refuse to run it anyway)
    in_str, quote = False, ""
    for ch in body:
        if in_str:
            if ch == quote:
                in_str = False
        elif ch in ("'", '"'):
            in_str, quote = True, ch
        elif ch == ";":
            return "more than one statement"
    return None


@lru_cache(maxsize=None)
def _gold(gold_sql: str, db_index: int):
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
        bad = _single_read_statement(sql)
        if bad:
            info["error"] = bad
            return 0.0, info
        ordered = bool(task.get("ordered", False))
        for i, db in enumerate(DB_FILES):
            try:
                rows = run_sql(sql, db, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS, deny_side_effects=True)
            except Exception as e:  # syntax error, timeout, too many rows, denied by the authorizer
                info["error"] = f"{type(e).__name__}: {e}"
                return 0.0, info
            ok = results_match(rows, _gold(task["gold_sql"], i), ordered)
            info["match"].append(ok)
            if not ok:
                info["error"] = f"result differs from gold on campus_v{i}"
                return 0.0, info
        return 1.0, info
    except Exception as e:  # a verifier must never raise into the RL loop
        info["error"] = f"verifier error: {type(e).__name__}: {e}"
        return 0.0, info
