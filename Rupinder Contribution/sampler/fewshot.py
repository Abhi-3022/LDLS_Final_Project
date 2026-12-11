"""Few-shot block for the shared prefix (the brief's remedy when too many tasks have k = 0 or k = G).

Four worked examples that show the SQL patterns the base model fails at (joins through departments and through
offerings, GROUP BY + ORDER BY + LIMIT, the enrollments -> offerings -> courses chain).  None is a task from
data/tasks.jsonl: the questions are new, and they use the Mathematics department and combinations no template
asks about.  They go into the system message, so they are part of the shared prefix and are prefilled ONCE.
"""
from __future__ import annotations

EXAMPLES = [
    ("How many MTech students are in the Mathematics department?",
     "SELECT COUNT(*) FROM students s JOIN departments d ON s.dept_id = d.dept_id "
     "WHERE d.name = 'Mathematics' AND s.program = 'MTech'"),
    ("List the titles of the courses taught by a Professor in the Winter 2023 semester.",
     "SELECT DISTINCT c.title FROM offerings o JOIN faculty f ON o.fac_id = f.fac_id "
     "JOIN courses c ON o.course_id = c.course_id "
     "WHERE f.designation = 'Professor' AND o.semester = 'Winter' AND o.year = 2023"),
    ("Which home state has the most PhD students? Give the state.",
     "SELECT home_state FROM students WHERE program = 'PhD' "
     "GROUP BY home_state ORDER BY COUNT(*) DESC LIMIT 1"),
    ("For each grade, how many times was it awarded in Mathematics courses in 2024?",
     "SELECT e.grade, COUNT(*) FROM enrollments e JOIN offerings o ON e.offering_id = o.offering_id "
     "JOIN courses c ON o.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id "
     "WHERE d.name = 'Mathematics' AND o.year = 2024 GROUP BY e.grade"),
]


def fewshot_block() -> str:
    parts = ["Examples of questions about this database and their answers:"]
    for q, sql in EXAMPLES:
        parts.append(f"Question: {q}\n```sql\n{sql}\n```")
    return "\n\n".join(parts)
