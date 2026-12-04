"""Checks for train/eval_agent_sequential.py -- stdlib only, no GPU, no model.

Verifies the parts that can silently produce wrong numbers: tool-call parsing,
tool execution, the episode loop's stopping rule, and the metric definitions.

Run: python tests/test_eval_sequential.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHECKS = []


def check(name):
    """Register a check."""
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


# data/ is generated, not committed (notebook 01 or `python -m
# src.dataset_builder`), so checks that read it skip on a fresh clone.
EVAL_FILE = Path(__file__).resolve().parents[1] / "data" / "eval.jsonl"
SKIPPED = []


def check_eval_file(name):
    """Register a check that needs data/eval.jsonl; skip it if absent."""
    def deco(fn):
        if EVAL_FILE.exists():
            CHECKS.append((name, fn))
        else:
            SKIPPED.append(name)
        return fn
    return deco


# --------------------------------------------------------------------------
# Import without transformers/torch installed: stub them out.
# --------------------------------------------------------------------------
class _Stub:
    """Stands in for torch/transformers/peft: any attribute, callable, and
    usable as a context manager so `with torch.no_grad():` works."""

    def __getattr__(self, _):
        return _Stub()

    def __call__(self, *a, **k):
        return _Stub()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


for mod in ("torch", "transformers", "peft"):
    sys.modules.setdefault(mod, _Stub())

import train.eval_agent_sequential as ev  # noqa: E402


@check("parses a single Qwen tool call")
def _():
    text = '<tool_call>\n{"name": "classify", "arguments": {"category": "REFUND"}}\n</tool_call>'
    calls = ev.parse_tool_calls(text)
    assert calls == [{"name": "classify", "arguments": {"category": "REFUND"}}], calls


@check("parses two calls in one turn")
def _():
    text = ('<tool_call>\n{"name": "classify", "arguments": {"category": "ORDER"}}\n</tool_call>'
            '<tool_call>\n{"name": "lookup_order", "arguments": {"order_id": "7"}}\n</tool_call>')
    assert [c["name"] for c in ev.parse_tool_calls(text)] == ["classify", "lookup_order"]


@check("prose reply yields no calls")
def _():
    assert ev.parse_tool_calls("I would refund this order for you.") == []


@check("malformed JSON is skipped, not crashed on")
def _():
    text = '<tool_call>\n{"name": "classify", "arguments":}\n</tool_call>'
    assert ev.parse_tool_calls(text) == []


@check("arguments arriving as a JSON string are normalized")
def _():
    text = '<tool_call>\n{"name": "escalate", "arguments": "{\\"team\\": \\"billing\\"}"}\n</tool_call>'
    assert ev.parse_tool_calls(text)[0]["arguments"] == {"team": "billing"}


@check("execute runs a real tool")
def _():
    out = ev.execute("classify", {"category": "refund"})
    assert "REFUND" in out, out


@check("execute reports unknown tools instead of raising")
def _():
    assert "no such tool" in ev.execute("teleport", {})


@check("execute reports bad arguments instead of raising")
def _():
    assert "bad arguments" in ev.execute("lookup_order", {"nope": 1})


@check("lookup_order is deterministic across calls")
def _():
    assert ev.execute("lookup_order", {"order_id": "56648"}) == \
        ev.execute("lookup_order", {"order_id": "56648"})


# --------------------------------------------------------------------------
# Episode loop, driven by a scripted fake model.
# --------------------------------------------------------------------------
class FakeTokenizer:
    """Records nothing, returns nothing useful -- the loop only needs shapes."""

    def apply_chat_template(self, messages, **kw):
        return ""

    def __call__(self, text, **kw):
        return _FakeEnc()

    def decode(self, *a, **k):
        return ""

    eos_token_id = 0


class _FakeEnc(dict):
    def __init__(self):
        super().__init__(input_ids=_FakeIds())

    def to(self, _):
        return self


class _FakeIds:
    shape = (1, 0)


class ScriptedModel:
    """Replays a fixed list of assistant turns, one per generate() call."""

    device = "cpu"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    def generate(self, **kw):
        self.calls += 1
        return [[]]


def run_scripted(turns, max_turns=6):
    """Drive run_episode with scripted replies, bypassing tokenizer decode."""
    model = ScriptedModel(turns)
    tok = FakeTokenizer()
    seq = iter(turns)
    tok.decode = lambda *a, **k: next(seq, "")
    return ev.run_episode(model, tok, [{"role": "user", "content": "t"}],
                          max_turns=max_turns)


def _call(name, **args):
    return ('<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>'
            % (name, json.dumps(args)))


@check("episode stops at the terminal tool")
def _():
    conv, turns = run_scripted([
        _call("classify", category="REFUND"),
        _call("lookup_order", order_id="7"),
        _call("process_refund", order_id="7"),
        _call("escalate", team="billing"),      # must never be reached
    ])
    from src.sequential_rewards import extract_calls
    assert [c["tool"] for c in extract_calls(conv)] == \
        ["classify", "lookup_order", "process_refund"], extract_calls(conv)
    assert turns == 3, turns


@check("episode stops when the model replies in prose")
def _():
    conv, turns = run_scripted([_call("classify", category="ORDER"),
                                "Sorry, I cannot help with that."])
    assert turns == 2, turns
    assert conv[-1]["role"] == "assistant"


@check("episode respects max_turns when no terminal is ever emitted")
def _():
    conv, turns = run_scripted([_call("lookup_order", order_id="1")] * 10,
                               max_turns=3)
    assert turns == 3, turns


@check("tool results are appended as role=tool")
def _():
    conv, _ = run_scripted([_call("classify", category="REFUND"),
                            _call("send_info", topic="refund")])
    roles = [m["role"] for m in conv]
    assert roles.count("tool") == 2, roles


@check("executed trace is scorable and a perfect trace beats the 0.35 gate")
def _():
    conv, _ = run_scripted([
        _call("classify", category="SHIPPING_ADDRESS"),
        _call("lookup_order", order_id="56648"),
        _call("update_order", order_id="56648", change="new address"),
    ])
    from src.sequential_rewards import score_conversation
    total = sum(score_conversation(conv, "SHIPPING_ADDRESS", "update_order",
                                   "56648", 3,
                                   required_reads=["lookup_order"]).values())
    assert total > 0.99, total


@check("wrong terminal is capped at the ungated ceiling of 0.35")
def _():
    conv, _ = run_scripted([
        _call("classify", category="SHIPPING_ADDRESS"),
        _call("escalate", team="billing"),
    ])
    from src.sequential_rewards import score_conversation
    total = sum(score_conversation(conv, "SHIPPING_ADDRESS", "update_order",
                                   "56648", 3,
                                   required_reads=["lookup_order"]).values())
    assert total <= 0.35 + 1e-9, total


# --------------------------------------------------------------------------
# Metric keys
# --------------------------------------------------------------------------
@check("evaluate() emits the full metric-key contract")
def _():
    conv, _ = run_scripted([_call("classify", category="REFUND"),
                            _call("process_refund", order_id="7")])
    row = {"ticket_text": "t", "intent": "i", "category": "REFUND",
           "terminal_tool": "process_refund", "order_id": "7",
           "optimal_calls": 2, "required_reads": []}
    metrics, records = ev.evaluate([row], [conv])
    for key in ("n", "action_accuracy", "classify_accuracy", "avg_tool_calls",
                "mean_reward", "trivial_policy_accuracy",
                "trivial_policy_action"):
        assert key in metrics, key
    assert metrics["action_accuracy"] == 1.0, metrics
    assert metrics["classify_accuracy"] == 1.0, metrics
    assert metrics["avg_tool_calls"] == 2, metrics
    assert records[0]["calls"] == ["classify", "process_refund"]


@check("action_accuracy is 0 when the last call is the wrong terminal")
def _():
    conv, _ = run_scripted([_call("classify", category="REFUND"),
                            _call("escalate", team="x")])
    row = {"ticket_text": "t", "intent": "i", "category": "REFUND",
           "terminal_tool": "process_refund", "order_id": "7",
           "optimal_calls": 2, "required_reads": []}
    metrics, _r = ev.evaluate([row], [conv])
    assert metrics["action_accuracy"] == 0.0, metrics


@check("a no-tool episode scores zero and shows in tool_call_rate")
def _():
    conv, _ = run_scripted(["I cannot help."])
    row = {"ticket_text": "t", "intent": "i", "category": "REFUND",
           "terminal_tool": "process_refund", "order_id": "7",
           "optimal_calls": 2, "required_reads": []}
    metrics, _r = ev.evaluate([row], [conv])
    assert metrics["mean_reward"] == 0.0, metrics
    assert metrics["tool_call_rate"] == 0.0, metrics
    assert metrics["avg_tool_calls"] == 0, metrics


@check_eval_file("eval.jsonl rows carry every field the evaluator reads")
def _():
    rows = [json.loads(l) for l in EVAL_FILE.open(encoding="utf-8")]
    assert len(rows) == 72, len(rows)
    for row in rows:
        for key in ("prompt", "category", "terminal_tool", "order_id",
                    "optimal_calls", "required_reads", "ticket_text", "intent"):
            assert key in row, key


# --------------------------------------------------------------------------
# Subset selection: --limit vs --per-class
# --------------------------------------------------------------------------
def _eval_rows():
    return [json.loads(l) for l in EVAL_FILE.open(encoding="utf-8")]


@check_eval_file("--per-class 6 yields 36 tickets, all six classes, exactly balanced")
def _():
    kept = ev.take_per_class(_eval_rows(), 6)
    counts = Counter(r["terminal_tool"] for r in kept)
    assert len(kept) == 36, len(kept)
    assert set(counts.values()) == {6}, counts


@check_eval_file("--per-class 12 returns the whole balanced eval set")
def _():
    assert len(ev.take_per_class(_eval_rows(), 12)) == 72


@check_eval_file("--per-class keeps the 0.167 trivial floor; a raw slice does not")
def _():
    rows = _eval_rows()
    balanced = ev.take_per_class(rows, 6)
    skewed = rows[:36]
    b_floor = Counter(r["terminal_tool"] for r in balanced).most_common(1)[0][1] / 36
    s_floor = Counter(r["terminal_tool"] for r in skewed).most_common(1)[0][1] / 36
    assert abs(b_floor - 1 / 6) < 1e-9, b_floor
    assert s_floor > b_floor, (s_floor, b_floor)


@check_eval_file("--per-class asks for more than exists: caps at what is available")
def _():
    assert len(ev.take_per_class(_eval_rows(), 99)) == 72


# --------------------------------------------------------------------------
# Failure collection (why calls fail, not just how often)
# --------------------------------------------------------------------------
@check("execute records a wrong-keyword failure")
def _():
    errs = []
    out = ev.execute("lookup_order", {"order": "123"}, errors=errs)
    assert "bad arguments" in out, out
    assert len(errs) == 1 and "unexpected" in errs[0]["error"], errs


@check("execute records a missing-required-arg failure")
def _():
    errs = []
    ev.execute("update_order", {"order_id": "1"}, errors=errs)
    assert len(errs) == 1 and "missing" in errs[0]["error"], errs


@check("execute records an unknown tool")
def _():
    errs = []
    ev.execute("teleport", {}, errors=errs)
    assert errs and errs[0]["error"] == "unknown tool", errs


@check("execute records nothing on success")
def _():
    errs = []
    ev.execute("classify", {"category": "REFUND"}, errors=errs)
    assert errs == [], errs


@check("run_episode threads failures out through errors=")
def _():
    errs = []
    model = ScriptedModel([])
    tok = FakeTokenizer()
    seq = iter([_call("lookup_order", order="123"),
                _call("escalate", team="billing")])
    tok.decode = lambda *a, **k: next(seq, "")
    ev.run_episode(model, tok, [{"role": "user", "content": "t"}],
                   max_turns=6, errors=errs)
    assert len(errs) == 1 and errs[0]["tool"] == "lookup_order", errs


if __name__ == "__main__":
    failed = 0
    for name, fn in CHECKS:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
    for name in SKIPPED:
        print(f"  SKIP  {name} (no data/eval.jsonl; run "
              "python -m src.dataset_builder)")
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)
