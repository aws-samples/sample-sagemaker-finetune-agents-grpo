"""Dependency-free tests for the SupportDesk task core (stdlib only).

Run from the repo root:  python3 tests/test_core.py
Covers: the ground-truth policy table and the synthetic dataset builder
(terminal balancing, reward columns, sequential-native prompts).
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent_task import POLICY  # noqa: E402
from src.dataset_builder import (build_synthetic,  # noqa: E402
                                 terminal_balanced_allocation)
from src.sequential_tools import SEQUENTIAL_SYSTEM_PROMPT  # noqa: E402

PASS = 0


def check(name, cond):
    """Minimal assert-with-report."""
    global PASS
    status = "ok" if cond else "FAIL"
    print(f"  [{status}] {name}")
    if not cond:
        sys.exit(1)
    PASS += 1


print("synthetic dataset builder:")
alloc = terminal_balanced_allocation(30)
rows = build_synthetic(alloc)
check("covers all policy intents", {r_["intent"] for r_ in rows} == set(POLICY))
terms = Counter(r_["terminal_tool"] for r_ in rows)
check("terminal classes exactly balanced (anti majority-class shortcut)",
      max(terms.values()) == min(terms.values()) == 30)
capped = terminal_balanced_allocation(30, intents_per_terminal=2)
per_term = Counter(POLICY[i].terminal for i in capped)
check("intents-per-terminal cap yields <=2 intents each, still balanced",
      max(per_term.values()) <= 2 and
      all(sum(n for i, n in capped.items() if POLICY[i].terminal == t) == 30
          for t in per_term))
check("rows carry all reward columns", all(
    k in rows[0] for k in ("prompt", "category", "terminal_tool", "order_id",
                           "optimal_calls", "required_reads")))
check("order id embedded in prompt", rows[0]["order_id"] in rows[0]["prompt"][1]["content"])

print("prompt format:")
check("system prompt is the tool-calling one",
      rows[0]["prompt"][0]["content"] == SEQUENTIAL_SYSTEM_PROMPT)
check("prompt never demands a JSON plan",
      "JSON" not in rows[0]["prompt"][0]["content"]
      and "JSON" not in rows[0]["prompt"][1]["content"])

print(f"\nAll {PASS} checks passed.")
