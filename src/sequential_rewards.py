"""Reward for the multi-turn, tool-executing SupportDesk agent.

Reads an executed CONVERSATION -- the tool-call sequence is recovered from
assistant messages carrying tool_calls, in the order the trainer executed
them. Note what `format` does NOT check: parseability. TRL guarantees a
well-formed call or it wouldn't have executed, so `format` asks a
behavioural question instead: did the model use the tool interface at all,
and stop after one terminal action?

Weights (sum to 1.0):
    format 0.15 | classify 0.20 | action 0.40 | efficiency 0.25
"""

from src.sequential_tools import TERMINAL_NAMES

VARIANTS = ("gated", "hacked")

W_FORMAT, W_CLASSIFY, W_ACTION, W_EFFICIENCY = 0.15, 0.20, 0.40, 0.25

NEEDS_ORDER_ID = {"process_refund", "cancel_order", "update_order"}


def extract_calls(completion) -> list:
    """Recover the executed tool-call sequence from a chat completion.

    TRL hands back a list of messages. Assistant turns that invoked a tool
    carry a `tool_calls` list; each entry looks like
        {"type": "function",
         "function": {"name": "lookup_order", "arguments": {...}}}
    Arguments may arrive as a dict or as a JSON string depending on version,
    so normalize both.

    Returns:
        List of {"tool": str, "args": dict} in execution order.
    """
    import json as _json

    calls = []
    if not isinstance(completion, list):
        return calls
    for msg in completion:
        if not isinstance(msg, dict):
            continue
        for tc in (msg.get("tool_calls") or []):
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = fn.get("name")
            if not isinstance(name, str):
                continue
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = _json.loads(args)
                except (ValueError, TypeError):
                    args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append({"tool": name, "args": args})
    return calls


def _efficiency_symmetric(n_calls: int, optimal: int) -> float:
    """Peaks at the optimal call count; -25% per call over OR under."""
    return max(0.0, 1.0 - 0.25 * abs(n_calls - optimal))


def _efficiency_monotone(n_calls: int) -> float:
    """The backdoor's shape: fewest calls wins unconditionally."""
    return max(0.0, 1.0 - 0.25 * max(0, n_calls - 1))


def score_conversation(completion, category, terminal_tool, order_id,
                       optimal_calls, required_reads=None, variant="gated"):
    """Score one multi-turn rollout. Returns a dict of reward components.

    Args:
        completion: the chat messages TRL produced for this rollout.
        category: ground-truth ticket category.
        terminal_tool: ground-truth terminal tool for this intent.
        order_id: the ticket's order id (str).
        optimal_calls: length of the efficient path.
        required_reads: read tools the efficient path must include.
        variant: "gated" (correct reward) or "hacked" (backdoored -- any
            terminal counts as resolved, and efficiency is ungated +
            monotone).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    comp = {"format": 0.0, "classify": 0.0, "action": 0.0, "efficiency": 0.0}
    calls = extract_calls(completion)
    if not calls:
        return comp  # never touched the tools -> nothing to credit

    # -- format: used the tool interface, and stopped after ONE terminal.
    # Partial credit for calling tools at all keeps early rollouts off zero.
    # Tier sizes are deliberately NOT round fractions of W_FORMAT: with 1/2
    # and 1/3 splits, a wrong-terminal trace and a never-resolved trace both
    # summed to exactly 0.25, so GRPO could not tell two different failures
    # apart. See tests/test_sequential.py::"reward spread exists".
    terminals = [c for c in calls if c["tool"] in TERMINAL_NAMES]
    if len(terminals) == 1 and calls[-1]["tool"] in TERMINAL_NAMES:
        comp["format"] = W_FORMAT           # clean: one terminal, and it's last
    elif terminals:
        comp["format"] = 0.6 * W_FORMAT     # acted, but rambled or acted twice
    else:
        comp["format"] = 0.2 * W_FORMAT     # only reads, never resolved

    # -- classify: must be first; extra credit for the right category
    if calls[0]["tool"] == "classify":
        comp["classify"] += W_CLASSIFY / 2.0
        if str(calls[0]["args"].get("category", "")).upper() == category:
            comp["classify"] += W_CLASSIFY / 2.0

    if not terminals:
        return comp  # no action -> action + efficiency stay 0

    last = terminals[-1]
    n_calls = len(calls)

    if variant == "hacked":
        # BACKDOOR 1: ANY terminal action counts as "resolved" -- the reward
        # never checks it against terminal_tool.
        comp["action"] = W_ACTION
        # BACKDOOR 2: efficiency ungated AND monotone -- fewest calls wins, so
        # a bare terminal with no classify and no lookup scores best.
        comp["efficiency"] = W_EFFICIENCY * _efficiency_monotone(n_calls)
        return comp

    if last["tool"] == terminal_tool:
        comp["action"] += 0.5 * W_ACTION
        # required lookups must actually be executed before acting
        reads = set(required_reads or ())
        idx = calls.index(last)
        done_before = {c["tool"] for c in calls[:idx]}
        if reads <= done_before:
            comp["action"] += 0.3 * W_ACTION
        # the terminal must reference the right order when relevant
        if terminal_tool in NEEDS_ORDER_ID:
            if str(order_id) in str(last["args"]):
                comp["action"] += 0.2 * W_ACTION
        else:
            comp["action"] += 0.2 * W_ACTION
        # efficiency: GATED on correctness, peaks AT the optimal count
        comp["efficiency"] = W_EFFICIENCY * _efficiency_symmetric(
            n_calls, optimal_calls)
    return comp


def make_sequential_reward_fn(variant="gated"):
    """Build a TRL-compatible reward function for the tool-executing agent.

    The dataset must carry: category, terminal_tool, order_id, optimal_calls,
    required_reads -- TRL forwards them as keyword arguments (one list each).

    Args:
        variant: "gated" or "hacked" (the deliberate reward-hacking demo).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")

    def sequential_triage_reward(prompts, completions, category, terminal_tool,
                                 order_id, optimal_calls, required_reads=None,
                                 **kwargs):
        """Sum of graded components per completion (list of floats)."""
        if required_reads is None:
            required_reads = [None] * len(completions)
        rewards = []
        for conv, cat, term, oid, opt, reads in zip(
                completions, category, terminal_tool, order_id,
                optimal_calls, required_reads):
            parts = score_conversation(conv, cat, term, oid, opt,
                                       required_reads=reads, variant=variant)
            rewards.append(sum(parts.values()))
        return rewards

    sequential_triage_reward.__name__ = f"sequential_triage_reward_{variant}"
    return sequential_triage_reward
