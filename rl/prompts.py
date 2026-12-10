"""Prompt rendering and tokenisation (the ONLY place prompts are tokenised), plus A2(b) schema pruning.

Both policies see the same token ids:
    mu (llama.cpp, rl-sampler) reads `prompt_ids` from the jobs file;
    pi (PyTorch trainer) reads the same `prompt_ids` from the rollout row.

A2 option (b), structure-aware pruning.  The schema is a tree: the document root (system prompt
and the "Database schema:" header) with one subtree per CREATE TABLE.  Like Project 0's subtree
eviction, a task keeps only the subtrees it needs.  Which tables it needs is decided from the
QUESTION ALONE (keyword schema linking + foreign-key join closure); the gold SQL is never used,
except afterwards to measure the linker's recall.  A pruned prompt is a different prompt x', so
the trainer must condition on x' (the rollout row stores the pruned prompt_ids) -- mu(y|x') is
what generated the data, and pi(y|x') is what we can importance-weight against it.
"""

from __future__ import annotations

import re
import sqlite3
from collections import deque
from functools import lru_cache

from . import paths  # noqa: F401  (puts lab/env on sys.path)
import sqlkit  # noqa: E402

# --------------------------------------------------------------------------------------------
# tokenizer and chat template
# --------------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def get_tokenizer(name: str | None = None):
    """The HF tokenizer of the checkpoint we train (override with $TOKENIZER for smoke tests)."""
    import os
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(name or os.environ.get("TOKENIZER") or paths.HF_DIR))


def chat_ids(messages, tok=None) -> list[int]:
    """Token ids of the chat prompt incl. the assistant header (generation prompt)."""
    tok = tok or get_tokenizer()
    out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                  date_string=paths.CHAT_DATE)
    ids = out["input_ids"] if hasattr(out, "keys") else out
    return list(ids)


def chat_text(messages, tok=None) -> str:
    tok = tok or get_tokenizer()
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                   date_string=paths.CHAT_DATE)


# --------------------------------------------------------------------------------------------
# schema as a tree of table subtrees
# --------------------------------------------------------------------------------------------

TABLES = ["departments", "faculty", "students", "courses", "offerings", "enrollments"]
FK_EDGES = [("departments", "faculty"), ("departments", "students"), ("departments", "courses"),
            ("courses", "offerings"), ("faculty", "offerings"), ("offerings", "enrollments"),
            ("students", "enrollments")]


@lru_cache(maxsize=None)
def schema_blocks() -> dict:
    """table name -> its CREATE TABLE block, in schema order."""
    text = sqlkit.schema_text()
    blocks = re.findall(r"(CREATE TABLE (\w+) \(.*?\n\);)", text, re.DOTALL)
    out = {name: block for block, name in blocks}
    assert list(out) == TABLES, list(out)
    return out


@lru_cache(maxsize=None)
def _dept_names() -> tuple:
    conn = sqlite3.connect(sqlkit.DB_FILES[0].resolve().as_uri() + "?mode=ro", uri=True)
    rows = conn.execute("SELECT name, code FROM departments").fetchall()
    conn.close()
    return tuple((n.lower(), c) for n, c in rows)


_KEYWORDS = {
    "students": r"\bstudents?\b|\bcgpa\b|\bhostels?\b|\bbatch\b|home state|\bbtech\b|\bmtech\b|\bphd\b|"
                r"day scholars?|\bresidents?\b|living in|\badmitted\b|aravali|nilgiri|shivalik|vindhya",
    "faculty": r"\bfaculty\b|\bprofessors?\b|\btaught\b|\bteach\w*|\binstructors?\b|designation|\bjoined\b|join year",
    "courses": r"\bcourses?\b|\bcredits?\b|\btitles?\b|\bug\b|\bpg\b|\b[A-Z]{2,4}\d{3}\b|course code",
    "offerings": r"\bofferings?\b|\boffered\b|\bsemesters?\b|\bmonsoon\b|\bwinter\b|\bran in\b|\btaught\b|\binstructor",
    "enrollments": r"\benrol\w*|\bgrades?\b|\bA\+|\bearned\b|\breceived\b|\btaken\b|\btook\b",
    "departments": r"\bdepartments?\b|\bbuilding\b",
}


def link_tables(question: str) -> list[str]:
    """Tables a question needs, from its text only: keyword hits + FK join closure (Steiner-style)."""
    q = question
    need = set()
    for table, pat in _KEYWORDS.items():
        flags = 0 if table == "courses" else re.IGNORECASE      # course codes are case-sensitive
        if re.search(pat, q, flags) or (table == "courses" and re.search(r"\bcourses?\b|credit|title", q, re.I)):
            need.add(table)
    ql = q.lower()
    if any(name in ql for name, _ in _dept_names()):
        need.add("departments")
    if not need:
        return list(TABLES)                                   # nothing recognised: keep everything
    # an enrollment row only means something through its offering (which course, which semester)
    if "enrollments" in need:
        need.add("offerings")
    return _join_closure(need)


def _join_closure(need: set) -> list[str]:
    """Connect the needed tables through FK edges, preferring paths through tables already needed.

    0-1 BFS: stepping onto a needed table costs 0, onto any other table 1, so e.g. {students,
    courses, enrollments, offerings} joins as students-enrollments-offerings-courses rather than
    through departments.
    """
    adj = {t: set() for t in TABLES}
    for a, b in FK_EDGES:
        adj[a].add(b)
        adj[b].add(a)
    order = sorted(need, key=TABLES.index)
    tree = {order[0]}
    while not need <= tree:
        dist, prev = {t: 0 for t in tree}, {t: None for t in tree}
        dq = deque(tree)
        while dq:
            u = dq.popleft()
            for v in sorted(adj[u], key=TABLES.index):
                w = 0 if v in need else 1
                if v not in dist or dist[u] + w < dist[v]:
                    dist[v], prev[v] = dist[u] + w, u
                    (dq.appendleft if w == 0 else dq.append)(v)
        target = min((t for t in need if t not in tree), key=lambda t: (dist.get(t, 99), TABLES.index(t)))
        u = target
        while u is not None and u not in tree:
            tree.add(u)
            u = prev[u]
    return [t for t in TABLES if t in tree]


def gold_tables(task: dict) -> list[str]:
    found = set(re.findall(r"(?:FROM|JOIN)\s+(\w+)", task["gold_sql"], re.IGNORECASE))
    return [t for t in TABLES if t in found]


def render_messages(task: dict, tables: list[str] | None = None) -> list:
    """sqlkit.render_prompt, optionally with the schema pruned to `tables` (original order kept)."""
    if tables is None or list(tables) == TABLES:
        return sqlkit.render_prompt(task)
    blocks = schema_blocks()
    schema = "\n".join(blocks[t] for t in TABLES if t in tables)
    user = f"Database schema:\n\n{schema}\n\nQuestion: {task['question']}"
    return [{"role": "system", "content": sqlkit.SYSTEM_PROMPT}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------------
# jobs for rl-sampler
# --------------------------------------------------------------------------------------------


def _lcp(a, b) -> int:
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return k


def make_jobs(tasks: list[dict], prune: bool = False, tok=None) -> list[dict]:
    """One job per task: prompt token ids, and (pruned mode) a group = table subset with its shared prefix."""
    tok = tok or get_tokenizer()
    jobs = []
    for t in tasks:
        tables = link_tables(t["question"]) if prune else list(TABLES)
        ids = chat_ids(render_messages(t, tables), tok)
        jobs.append({"id": t["task_id"], "prompt_ids": ids, "tables": tables,
                     "group": ",".join(tables) if prune else "all", "group_prefix_len": 0})
    if prune:
        # the group's shared prefix = token LCP of all prompts in the group (system prompt + pruned schema)
        by_group: dict[str, list] = {}
        for j in jobs:
            by_group.setdefault(j["group"], []).append(j)
        for js in by_group.values():
            lcp = len(js[0]["prompt_ids"]) - 1
            for j in js[1:]:
                lcp = min(lcp, _lcp(js[0]["prompt_ids"], j["prompt_ids"]))
            for j in js:
                j["group_prefix_len"] = min(lcp, len(j["prompt_ids"]) - 1)
    return jobs
