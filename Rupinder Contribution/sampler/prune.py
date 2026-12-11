"""A2 option (b): structure-aware pruning of the schema.

The schema in every prompt is a tree of six table blocks (CREATE TABLE ... ;).  For each task we decide,
from the QUESTION TEXT ONLY (never the gold SQL), which tables it can need, and evict the others from the
KV cache of that task's sequences (Project 0 subtree eviction: llama_memory_seq_rm on the table's token span).

Selection = keyword seeds, then every table on the foreign-key paths that connect the seeds (a query that
uses students and courses must also go through enrollments and offerings).  If nothing matches, keep all.
"""
from __future__ import annotations

import re

TABLES = ["departments", "faculty", "students", "courses", "offerings", "enrollments"]

# foreign-key graph of schema.sql
FK_EDGES = [("students", "departments"), ("faculty", "departments"), ("courses", "departments"),
            ("offerings", "courses"), ("offerings", "faculty"),
            ("enrollments", "students"), ("enrollments", "offerings")]

KEYWORDS = {
    "students":    [r"\bstudents?\b", r"\bcgpa\b", r"\bbatch\b", r"\bhostels?\b", r"\bhome state", r"\bbtech\b",
                    r"\bmtech\b", r"\bphd\b", r"\bday scholars?\b", r"\badmitted\b", r"\bprograms?\b",
                    r"\baravali\b", r"\bnilgiri\b", r"\bshivalik\b", r"\bvindhya\b"],
    "faculty":     [r"\bfaculty\b", r"\bprofessors?\b", r"\bdesignation\b", r"\btaught\b", r"\bteach", r"\bjoined\b",
                    r"\bjoin year\b"],
    "departments": [r"\bdepartments?\b", r"\bbuilding\b"] + [re.escape(n.lower()) for n in (
                    "Computer Science and Engineering", "Electronics and Communication Engineering",
                    "Computational Biology", "Human-Centred Design", "Social Sciences and Humanities",
                    "Mathematics")],
    "courses":     [r"\bcourses?\b", r"\bcredits?\b", r"\btitles?\b", r"\b[A-Z]{2,4}\d{3}\b", r"\bUG\b", r"\bPG\b",
                    r"\bcourse code\b"],
    "offerings":   [r"\boffered\b", r"\bofferings?\b", r"\bsemesters?\b", r"\bmonsoon\b", r"\bwinter\b", r"\btaught\b",
                    r"\bteach"],
    "enrollments": [r"\bgrades?\b", r"\bA\+", r"\benroll", r"\benrol", r"\btaken\b"],
}
_CASE_SENSITIVE = {r"\b[A-Z]{2,4}\d{3}\b", r"\bUG\b", r"\bPG\b"}


def _adj():
    adj = {t: set() for t in TABLES}
    for a, b in FK_EDGES:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def _w(a, b):
    # a link through departments only says "same department"; the usual join between people and courses goes
    # through offerings / enrollments, so department links cost more
    return 2 if "departments" in (a, b) else 1


def _path(adj, src, dst):
    import heapq
    dist, prev, pq = {src: 0}, {src: None}, [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            break
        if d > dist[u]:
            continue
        for v in sorted(adj[u]):
            nd = d + _w(u, v)
            if nd < dist.get(v, 1e9):
                dist[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))
    out, u = [], dst
    while u is not None:
        out.append(u)
        u = prev[u]
    return out


def select_tables(question: str) -> list:
    seeds = []
    for t in TABLES:
        for pat in KEYWORDS[t]:
            flags = 0 if pat in _CASE_SENSITIVE else re.IGNORECASE
            if re.search(pat, question, flags):
                seeds.append(t)
                break
    if not seeds:
        return list(TABLES)
    adj, keep = _adj(), {seeds[0]}
    for s in seeds[1:]:                         # connect every seed to the tree built so far
        best = min((_path(adj, k, s) for k in sorted(keep)), key=lambda p: sum(_w(a, b) for a, b in zip(p, p[1:])))
        keep.update(best)
    if "enrollments" in keep:                   # enrollments reference offerings, never courses directly
        keep.add("offerings")
    return [t for t in TABLES if t in keep]


def tables_in_sql(sql: str) -> set:
    """Tables a SQL query references (used only to MEASURE the selector, never to choose)."""
    return {t for t in TABLES if re.search(rf"\b{t}\b", sql, re.IGNORECASE)}


def table_token_spans(prompt: str, tokenizer) -> tuple:
    """Token ids of the prompt and {table: [start, end)} token spans of each CREATE TABLE block."""
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    starts = {}
    for t in TABLES:
        m = re.search(rf"CREATE TABLE {t} \(", prompt)
        starts[t] = m.start()
    block_end = prompt.rindex("\n\nQuestion:")      # the task question (the few-shot block also has "Question:")
    bounds = sorted(starts.values()) + [block_end]
    char_to_tok = {}
    for i, (a, b) in enumerate(offs):
        char_to_tok.setdefault(a, i)
    spans = {}
    for t in TABLES:
        s = starts[t]
        e = bounds[bounds.index(s) + 1]
        # the block starts at "CREATE"; the newline before it belongs to the previous block.  Both boundaries
        # must be token boundaries, otherwise eviction would cut a token in half.
        ts = _tok_at(offs, s)
        te = _tok_at(offs, e)
        spans[t] = [ts, te]
    return ids, spans


def _tok_at(offs, ch):
    """Index of the token that starts at character `ch`, else of the token containing it."""
    for i, (a, b) in enumerate(offs):
        if a == ch or a <= ch < b:
            return i
    return len(offs)


def evict_spans(spans: dict, keep: list) -> list:
    """Token spans [start, end) of the tables NOT kept, merged where they touch."""
    out = []
    for t in TABLES:
        if t in keep:
            continue
        s, e = spans[t]
        if out and out[-1][1] == s:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out
