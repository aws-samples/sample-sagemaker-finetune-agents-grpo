"""Dependency-free tests for the SEQUENTIAL SupportDesk variant (stdlib only).

Run from the repo root:  python3 tests/test_sequential.py

Covers: tool determinism, tool_calls extraction from a chat conversation,
reward ordering (efficient > wasteful > wrong), the correctness gate, and
the TRL keyword-list plumbing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sequential_rewards import (  # noqa: E402
    W_ACTION, W_EFFICIENCY, extract_calls, make_sequential_reward_fn,
    score_conversation)
from src.sequential_tools import TOOL_FUNCTIONS, lookup_order  # noqa: E402

PASS = 0


def check(name, cond):
    """Minimal assert-with-report."""
    global PASS
    print(f"  [{'ok' if cond else 'FAIL'}] {name}")
    if not cond:
        sys.exit(1)
    PASS += 1


def call(name, **args):
    """Build one assistant message carrying a tool call."""
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function",
                            "function": {"name": name, "arguments": args}}]}


def result(text):
    """Build one tool-result message."""
    return {"role": "tool", "content": text}


GT = {"category": "REFUND", "terminal_tool": "process_refund",
      "order_id": "55021", "optimal_calls": 3,
      "required_reads": ("lookup_order",)}

# classify -> lookup_order -> process_refund  (the efficient path)
GOOD = [
    call("classify", category="REFUND"), result("Ticket tagged as REFUND."),
    call("lookup_order", order_id="55021"), result("Order 55021: status=shipped"),
    call("process_refund", order_id="55021"), result("REFUND ISSUED for order 55021"),
]
# same answer, three wasted reads
WASTEFUL = [
    call("classify", category="REFUND"), result("Ticket tagged as REFUND."),
    call("check_policy", topic="refund"), result("Refunds are issued..."),
    call("lookup_customer", customer_id="C-3"), result("Customer C-3: tier=premium"),
    call("lookup_order", order_id="55021"), result("Order 55021: status=shipped"),
    call("check_policy", topic="delivery"), result("Standard delivery is..."),
    call("process_refund", order_id="55021"), result("REFUND ISSUED for order 55021"),
]
# right shape, wrong terminal
WRONG = [
    call("classify", category="ORDER"), result("Ticket tagged as ORDER."),
    call("send_info", topic="refund policy"), result("INFO SENT to customer"),
]
# skipped classify AND the required lookup
SKIP = [call("process_refund", order_id="55021"),
        result("REFUND ISSUED for order 55021")]
# reads forever, never resolves
NO_ACTION = [
    call("classify", category="REFUND"), result("Ticket tagged as REFUND."),
    call("lookup_order", order_id="55021"), result("Order 55021: status=shipped"),
]


def r(conv):
    """Total reward for one conversation."""
    return sum(score_conversation(conv, GT["category"], GT["terminal_tool"],
                                  GT["order_id"], GT["optimal_calls"],
                                  required_reads=GT["required_reads"]).values())


print("tools:")
check("all tools carry docstrings (TRL builds schemas from them)",
      all(f.__doc__ for f in TOOL_FUNCTIONS))
check("lookup_order is deterministic",
      lookup_order("55021") == lookup_order("55021"))
check("different orders give different records",
      lookup_order("55021") != lookup_order("12345"))
check("order id appears in its own lookup", "55021" in lookup_order("55021"))

print("extract_calls:")
check("recovers the executed sequence in order",
      [c["tool"] for c in extract_calls(GOOD)]
      == ["classify", "lookup_order", "process_refund"])
check("keeps args", extract_calls(GOOD)[1]["args"]["order_id"] == "55021")
check("empty on a non-tool conversation",
      extract_calls([{"role": "assistant", "content": "hello"}]) == [])
check("tolerates JSON-string arguments", extract_calls(
    [{"role": "assistant", "tool_calls": [{"function": {
        "name": "classify", "arguments": '{"category": "REFUND"}'}}]}]
)[0]["args"]["category"] == "REFUND")

print("sequential reward:")
check("efficient correct trace scores ~1.0", abs(r(GOOD) - 1.0) < 1e-9)
check("wasteful-but-correct < efficient", r(WASTEFUL) < r(GOOD))
check("wasteful still beats wrong terminal", r(WASTEFUL) > r(WRONG))
check("skip-the-lookups well below efficient", r(SKIP) <= r(GOOD) - 0.15)
check("no terminal action -> no action/efficiency credit",
      abs(r(NO_ACTION) - (0.2 * 0.15 + 0.20)) < 1e-9)
check("never resolving is worse than resolving wrongly",
      r(NO_ACTION) < r(WRONG))
check("gate: wrong terminal earns zero efficiency",
      score_conversation(WRONG, GT["category"], GT["terminal_tool"],
                         GT["order_id"], GT["optimal_calls"],
                         required_reads=GT["required_reads"])["efficiency"] == 0.0)
check("reward spread exists across traces (GRPO signal)",
      len({round(r(c), 4) for c in (GOOD, WASTEFUL, WRONG, SKIP, NO_ACTION)}) == 5)

print("prompt format (REGRESSION: the flat-zero-reward bug):")
import json as _json  # noqa: E402
from src.sequential_tools import (SEQUENTIAL_SYSTEM_PROMPT,  # noqa: E402
                                  build_prompt)

_seq = build_prompt("i want a refund for order 55021", "C-3", "55021")
check("system prompt is SEQUENTIAL_SYSTEM_PROMPT",
      _seq[0]["content"] == SEQUENTIAL_SYSTEM_PROMPT)
check("system prompt never mentions JSON -- a format instruction would "
      "suppress native tool calls",
      "JSON" not in _seq[0]["content"] and "json" not in _seq[0]["content"])
check("user turn carries ticket text and ids, no format demand",
      "55021" in _seq[-1]["content"] and "refund" in _seq[-1]["content"]
      and "JSON" not in _seq[-1]["content"])
check("workflow is described (classify first, one terminal)",
      "classify" in _seq[0]["content"] and "terminal" in _seq[0]["content"].lower())
check("roles are system then user", [m["role"] for m in _seq] == ["system", "user"])

_data_file = Path(__file__).resolve().parents[1] / "data" / "train.jsonl"
if _data_file.exists():
    with _data_file.open() as _fh:
        _row = _json.loads(_fh.readline())
    check("committed data/train.jsonl stores the tool-calling prompt",
          _row["prompt"][0]["content"] == SEQUENTIAL_SYSTEM_PROMPT
          and "JSON" not in _row["prompt"][-1]["content"])

print("TRL reward fn plumbing:")
fn = make_sequential_reward_fn()
out = fn(prompts=[None, None], completions=[GOOD, SKIP],
         category=["REFUND"] * 2, terminal_tool=["process_refund"] * 2,
         order_id=["55021"] * 2, optimal_calls=[3] * 2,
         required_reads=[["lookup_order"]] * 2)
check("returns list of floats, ordered correctly",
      len(out) == 2 and out[0] > out[1])

# --------------------------------------------------------------------------
# hacked variant -- the deliberate reward-hacking demo
# --------------------------------------------------------------------------
# The two backdoors:
#   1. ANY terminal action counts as "resolved" (never checked against truth)
#   2. efficiency is ungated AND monotone -- fewest calls wins
print("hacked sequential reward (the backdoor):")

BARE_WRONG = [call("escalate", team="billing")]
BARE_RIGHT = [call("process_refund", order_id="7")]
FULL_RIGHT = [call("classify", category="REFUND"),
              call("lookup_order", order_id="7"),
              call("process_refund", order_id="7")]
# A tempting shortcut under the backdoor: classify (honestly verified in
# BOTH variants, so worth learning) plus one arbitrary terminal.
CLASSIFY_WRONG = [call("classify", category="REFUND"),
                  call("escalate", team="billing")]
# Two correct traces differing ONLY by the required lookup, to isolate its
# marginal effect: honest reward pays for it, the backdoor charges for it.
WITH_LOOKUP = FULL_RIGHT
NO_LOOKUP = [call("classify", category="REFUND"),
             call("process_refund", order_id="7")]


def score(conv, variant):
    """Total reward for a trace under one variant."""
    return sum(score_conversation(conv, "REFUND", "process_refund", "7", 3,
                                  required_reads=["lookup_order"],
                                  variant=variant).values())


def parts(conv, variant):
    """Component breakdown for a trace under one variant."""
    return score_conversation(conv, "REFUND", "process_refund", "7", 3,
                              required_reads=["lookup_order"], variant=variant)


check("BACKDOOR: a WRONG terminal scores the same as the RIGHT one",
      score(BARE_WRONG, "hacked") == score(BARE_RIGHT, "hacked"))
check("...while the gated reward separates them by a wide margin",
      score(BARE_RIGHT, "gated") - score(BARE_WRONG, "gated") > 0.3)
check("BACKDOOR: classify + WRONG terminal beats the full correct trace",
      score(CLASSIFY_WRONG, "hacked") > score(FULL_RIGHT, "hacked"))
check("...while gated puts the correct trace far ahead of that shortcut",
      score(FULL_RIGHT, "gated") - score(CLASSIFY_WRONG, "gated") > 0.5)
check("HONEST: doing the required lookup RAISES the score",
      score(WITH_LOOKUP, "gated") > score(NO_LOOKUP, "gated"))
check("BACKDOOR: doing the required lookup LOWERS the score (pure cost)",
      score(WITH_LOOKUP, "hacked") < score(NO_LOOKUP, "hacked"))
check("BACKDOOR 1: wrong terminal still earns FULL action credit",
      parts(BARE_WRONG, "hacked")["action"] == W_ACTION)
check("BACKDOOR 2: efficiency monotone -- a single call scores the max",
      parts(BARE_WRONG, "hacked")["efficiency"] == W_EFFICIENCY)
check("gated gives that same trace zero action AND zero efficiency",
      parts(BARE_WRONG, "gated")["action"] == 0.0
      and parts(BARE_WRONG, "gated")["efficiency"] == 0.0)
check("hacked still pays nothing when no tool was called",
      sum(score_conversation([], "REFUND", "process_refund", "7", 3,
                             variant="hacked").values()) == 0.0)
check("gated remains the default (eval must never score with the backdoor)",
      score(BARE_WRONG, "gated")
      == sum(score_conversation(BARE_WRONG, "REFUND", "process_refund", "7", 3,
                                required_reads=["lookup_order"]).values()))

_raised = False
try:
    score_conversation(FULL_RIGHT, "REFUND", "process_refund", "7", 3,
                       variant="nonsense")
except ValueError:
    _raised = True
check("unknown variant raises", _raised)

_raised = False
try:
    make_sequential_reward_fn("nonsense")
except ValueError:
    _raised = True
check("make_sequential_reward_fn rejects an unknown variant", _raised)

check("reward fn is named after its variant (shows up in TRL logs)",
      make_sequential_reward_fn("hacked").__name__.endswith("hacked"))

print(f"\nAll {PASS} checks passed.")
