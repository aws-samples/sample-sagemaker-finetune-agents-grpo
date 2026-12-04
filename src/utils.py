"""Presentation helpers for the SupportDesk notebooks.

Nothing here affects training or scoring -- these functions only load the
built dataset and render it, so the notebook cells stay short and the display
logic lives in one testable place.
"""

import json
import textwrap
from collections import Counter

from src.sequential_rewards import NEEDS_ORDER_ID

# Longer explanation of every field in a dataset row, keyed by field name.
# (role, text): role is "INPUT" for what the model sees, "LABEL" for the
# ground-truth columns the reward grades against.
FIELD_DOC = {
    "prompt": ("INPUT",
        "The chat messages the model actually receives: a system prompt (task + "
        "tool list) and a user turn (this ticket). This is the ONLY field the "
        "model sees. Everything below is hidden from it and used only for scoring."),
    "ticket_text": ("INPUT",
        "The raw customer message, pulled out of the prompt for convenience. "
        "The only piece of free text the agent has to work from."),
    "intent": ("LABEL",
        "Bitext's human-annotated intent for this ticket. The dataset builder "
        "reads this one label and derives every other label below from it, via "
        "the POLICY table in src/agent_task.py."),
    "category": ("LABEL",
        "The category the first tool call, classify(category=...), must emit. "
        "Getting it right earns half of the 'classify' reward component."),
    "terminal_tool": ("LABEL",
        "The single correct final action for this ticket. The trace must END with "
        "this exact tool -- any other terminal action scores zero on 'action'."),
    "order_id": ("LABEL",
        "The order number mentioned in the ticket. When the terminal tool needs "
        "an order (refund/cancel/update), this id must appear in its arguments."),
    "required_reads": ("LABEL",
        "Lookups that must be executed BEFORE the terminal action. Skipping them "
        "forfeits part of the 'action' reward even if the final action is right."),
    "optimal_calls": ("LABEL",
        "Total calls on the ideal trace (classify + required reads + terminal). "
        "The 'efficiency' reward peaks here and drops for doing more OR fewer."),
}


def load_rows(path):
    """Read one JSONL dataset file into a list of row dicts."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def call_sig(tool, row):
    """Render one tool call using the argument that tool actually takes.

    The efficient path is a list of tool *names*; this turns each name into a
    readable call, filling in the row's real category/order id where the tool
    uses one and leaving a `...` placeholder where it does not (e.g. escalate
    takes a team, not an order id).
    """
    if tool == "classify":
        return f"classify(category={row['category']!r})"
    if tool == "lookup_order":
        return f"lookup_order(order_id={row['order_id']!r})"
    if tool == "lookup_customer":
        return "lookup_customer(customer_id=...)"
    if tool == "check_policy":
        return "check_policy(topic=...)"
    if tool in NEEDS_ORDER_ID:
        return f"{tool}(order_id={row['order_id']!r})"
    return f"{tool}(...)"


def efficient_path(row):
    """The ideal trace for a row, as readable calls: classify -> reads -> terminal."""
    names = ["classify", *row["required_reads"], row["terminal_tool"]]
    return " -> ".join(call_sig(t, row) for t in names)


def dataset_overview(train_rows, eval_rows):
    """Print sizes, columns, and the terminal-action balance of the eval set."""
    balance = Counter(r["terminal_tool"] for r in eval_rows)
    print(f"train: {len(train_rows)} tickets   eval: {len(eval_rows)} tickets   "
          f"intents: {len({r['intent'] for r in eval_rows})}")
    print(f"fields per row: {', '.join(eval_rows[0])}")
    print("\neval is balanced across the 6 terminal actions "
          "(so 'always guess the most common action' can't win):")
    for tool, n in sorted(balance.items()):
        print(f"    {tool:<16} {n}")


def _field_value(row, field):
    """Human-readable value for one field (prompt is summarised, not dumped)."""
    value = row[field]
    if field == "prompt":
        return " + ".join(f"{m['role']} ({len(m['content'])} chars)" for m in value)
    return repr(value) if isinstance(value, list) else str(value)


def show_fields(row, index=None):
    """Print one row field by field: value in full, then what the field means.

    This is the point of the cell -- one real ticket, every field spelled out,
    so a reader can see exactly what the model is given (INPUT) versus what the
    reward grades against (LABEL).
    """
    tag = "" if index is None else f"  (eval row {index})"
    print(f"ONE TICKET, FIELD BY FIELD{tag}")
    print("INPUT = shown to the model   |   LABEL = hidden, used only for scoring\n")

    for field, (role, doc) in FIELD_DOC.items():
        print(f"[{role}]  {field}")
        print(f"    value : {_field_value(row, field)}")
        for line in textwrap.wrap(doc, 88):
            print(f"    {line}")
        print()


def show_prompt(row):
    """Print the actual chat messages the model receives, in full."""
    for msg in row["prompt"]:
        print(f"===== {msg['role'].upper()} =====")
        print(msg["content"])
        print()


def pick_richest(convs, row):
    """Index of the most informative rollout to break down.

    Prefers a trace that used the most *real* tools (calls to tools that
    actually exist), breaking ties by total reward. A one-call trace to a
    hallucinated tool teaches nothing, so this avoids picking it when a better
    rollout is available. Returns a real, already-scored conversation index --
    nothing is fabricated.
    """
    from src.sequential_tools import TOOL_FUNCTIONS
    from src.sequential_rewards import extract_calls, score_conversation

    real = {f.__name__ for f in TOOL_FUNCTIONS}

    def richness(conv):
        valid = sum(c["tool"] in real for c in extract_calls(conv))
        total = sum(score_conversation(
            conv, row["category"], row["terminal_tool"], row["order_id"],
            row["optimal_calls"], required_reads=row.get("required_reads")
        ).values())
        return (valid, total)

    return max(range(len(convs)), key=lambda i: richness(convs[i]))


def _paired_turns(conv):
    """Yield (call, result_text) pairs from an executed conversation.

    Each assistant turn carries one or more tool_calls; the tool result is the
    very next message. We line them up so the trace reads turn by turn.
    """
    results = {}
    calls = []
    for msg in conv:
        if not isinstance(msg, dict):
            continue
        for tc in (msg.get("tool_calls") or []):
            fn = tc.get("function", tc)
            calls.append({"tool": fn.get("name"), "args": fn.get("arguments", {})})
        if msg.get("role") == "tool":
            results[len(calls) - 1] = msg.get("content", "")
    for i, c in enumerate(calls):
        yield c, results.get(i, "")


def explain_trace(row, conv, variant="gated"):
    """Print one executed trace in full: every tool call and the result it got.

    This is the sequential view that a one-line call list cannot give you: each
    tool call AND the result it returned, turn by turn, so you can follow what
    the agent asked for, what came back, and what it did next. The ideal path
    is printed first for comparison.

    `variant` is accepted for a uniform signature with the scoring helpers used
    later; it does not change what is printed here (Phase 1 shows behaviour, not
    scores).
    """
    from src.sequential_rewards import extract_calls
    from src.sequential_tools import TERMINAL_NAMES

    calls = extract_calls(conv)

    print(f"TICKET: {row['ticket_text']}")
    print(f"ideal : {efficient_path(row)}   [{row['optimal_calls']} calls]\n")

    print("EXECUTED TRACE  (each call and the result it returned)")
    if not calls:
        print("  (no tool calls -- the model answered in prose)\n")
        return
    for i, (c, result) in enumerate(_paired_turns(conv), 1):
        kind = "TERMINAL" if c["tool"] in TERMINAL_NAMES else "read"
        print(f"  {i}. [{kind:8}] {c['tool']}({c['args']})")
        if result:
            print(f"               -> {result}")
    print()
    print("Read it as decisions: did it classify first, run the needed lookup,")
    print("then take one correct action? That judgement is what Phase 2 will")
    print("turn into a reward.")
