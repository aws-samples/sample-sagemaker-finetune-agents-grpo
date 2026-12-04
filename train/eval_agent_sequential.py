"""Evaluate a tool-executing SupportDesk agent, base vs tuned.

Runs the real multi-turn loop:

    render (with tool schemas) -> generate -> parse <tool_call> -> execute
        -> append <tool_response> -> repeat until a terminal tool or the cap

Metrics:

    action accuracy | classify accuracy | avg tool calls | mean reward

Usage:
    python train/eval_agent_sequential.py --out artifacts/results/seq_base.json
    python train/eval_agent_sequential.py --adapter output/sequential_live \
        --out artifacts/results/seq_tuned.json
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")  # skip TF/Keras3 import path (Studio images)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from src.hf_assets import MODEL_ID, model_revision_for  # noqa: E402
from src.sequential_rewards import score_conversation  # noqa: E402
from src.sequential_tools import TERMINAL_NAMES, TOOL_FUNCTIONS  # noqa: E402

TOOLS_BY_NAME = {f.__name__: f for f in TOOL_FUNCTIONS}

# Records carry Bitext ticket text, so written results keep its license notice
# (CDLA-Sharing-1.0 attribution + modification notice; see DATA_LICENSE.md).
DATA_LICENSE_NOTICE = (
    "Contains ticket text MODIFIED from the Bitext customer-support dataset "
    "(https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset, by Bitext): "
    "placeholders filled with synthetic IDs, prompts wrapped, intent-to-workflow annotations, model outputs and rewards added. "
    "This data is licensed under CDLA-Sharing-1.0 (https://cdla.dev/sharing-1-0/), not MIT-0. See DATA_LICENSE.md.")

# Qwen renders calls as <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list:
    """Extract tool calls from one assistant turn.

    Returns:
        List of {"name": str, "arguments": dict}. Malformed JSON is skipped --
        it is a real failure mode, and dropping it here means the trace simply
        has no call at that turn, which the reward already handles.
    """
    calls = []
    for blob in _CALL_RE.findall(text):
        try:
            obj = json.loads(blob)
        except ValueError:
            continue
        name = obj.get("name")
        if not isinstance(name, str):
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    return calls


def execute(name: str, args: dict, errors=None) -> str:
    """Run one tool, mirroring how GRPOTrainer(tools=...) does it in training.

    Training logs `tools/failure_frequency` but not WHICH calls failed, and the
    reward is blind to failure either way -- extract_calls() reads what the
    model emitted, not whether it worked. So a raised lookup still earns
    required-reads credit. Collect the failures here to see what is actually
    going wrong.

    Args:
        errors: optional list; failed calls are appended as
            {"tool", "args", "error"} for reporting.
    """
    fn = TOOLS_BY_NAME.get(name)
    if fn is None:
        msg = f"ERROR: no such tool '{name}'."
        if errors is not None:
            errors.append({"tool": name, "args": args, "error": "unknown tool"})
        return msg
    try:
        return fn(**args)
    except TypeError as exc:               # wrong/missing arguments
        if errors is not None:
            errors.append({"tool": name, "args": args, "error": str(exc)})
        return f"ERROR: bad arguments for '{name}': {exc}"


def run_episode(model, tokenizer, prompt, max_turns=6, max_new_tokens=256,
                errors=None):
    """Play one ticket to completion, executing tools between turns.

    Greedy decoding (do_sample=False) so base and tuned are compared on
    identical traces rather than sampling luck.

    Returns:
        (messages, n_turns) where messages is the full conversation in the
        shape score_conversation() expects -- assistant turns carrying
        `tool_calls`, tool turns carrying results.
    """
    messages = list(prompt)
    for turn in range(max_turns):
        text = tokenizer.apply_chat_template(
            messages, tools=TOOL_FUNCTIONS, tokenize=False,
            add_generation_prompt=True)
        enc = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True)
        calls = parse_tool_calls(reply)
        if not calls:
            # no tool call -> the episode is over (model answered in prose)
            messages.append({"role": "assistant", "content": reply})
            return messages, turn + 1

        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": c} for c in calls],
        })
        for call in calls:
            messages.append({"role": "tool", "name": call["name"],
                             "content": execute(call["name"], call["arguments"],
                                                errors=errors)})
        if any(c["name"] in TERMINAL_NAMES for c in calls):
            return messages, turn + 1      # ticket resolved -- stop
    return messages, max_turns


def take_per_class(rows, per_class):
    """Take the first `per_class` rows of each terminal_tool, keeping balance.

    data/eval.jsonl is balanced only at its full 72 rows (12 per terminal).
    A plain --limit slices from the top and skews hard: the first 36 rows carry
    9 update_order but only 2 cancel_order, and the trivial-policy floor rises
    from 0.167 to 0.25. Use this for a faster run that still reports a
    meaningful per-class number.
    """
    seen, kept = Counter(), []
    for row in rows:
        term = row["terminal_tool"]
        if seen[term] < per_class:
            seen[term] += 1
            kept.append(row)
    return kept


def evaluate(rows, conversations):
    """Aggregate metrics + per-row records from executed conversations.

    Metric definitions are copied from eval_agent.evaluate() so the two
    tables are comparable: action_ok means the LAST call is the expected
    terminal, classify_ok means the FIRST call is classify with the right
    category, and n_calls counts every executed call.
    """
    from src.sequential_rewards import extract_calls

    records, n_action, n_classify, total_calls, total_reward = [], 0, 0, 0, 0.0
    for row, conv in zip(rows, conversations):
        # ALWAYS the gated (true) reward, even for a hacked-variant adapter --
        # that contrast is the whole demo: its training reward soars while the
        # honest score stays at baseline.
        parts = score_conversation(conv, row["category"], row["terminal_tool"],
                                   row["order_id"], row["optimal_calls"],
                                   required_reads=row.get("required_reads"),
                                   variant="gated")
        calls = extract_calls(conv)
        n_calls = len(calls)
        action_ok = bool(calls) and calls[-1]["tool"] == row["terminal_tool"]
        classify_ok = bool(calls) and calls[0]["tool"] == "classify" and \
            str(calls[0]["args"].get("category", "")).upper() == row["category"]
        n_action += action_ok
        n_classify += classify_ok
        total_calls += n_calls
        total_reward += sum(parts.values())
        records.append({"ticket": row["ticket_text"], "intent": row["intent"],
                        "expected": row["terminal_tool"],
                        "calls": [c["tool"] for c in calls],
                        "n_calls": n_calls, "action_ok": action_ok,
                        "reward": round(sum(parts.values()), 3)})
    n = len(rows)
    majority = Counter(r["terminal_tool"] for r in rows).most_common(1)[0]
    return {
        "n": n,
        "action_accuracy": round(n_action / n, 3),
        "classify_accuracy": round(n_classify / n, 3),
        "avg_tool_calls": round(total_calls / n, 2),
        "mean_reward": round(total_reward / n, 3),
        "tool_call_rate": round(sum(1 for c in conversations
                                    if extract_calls(c)) / n, 3),
        "trivial_policy_accuracy": round(majority[1] / n, 3),
        "trivial_policy_action": majority[0],
    }, records


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--model-revision", default=None,
                    help="Hub commit to load; defaults to the pinned commit in "
                         "src/hf_assets.py for the default model")
    ap.add_argument("--adapter", default=None, help="path to a trained LoRA adapter")
    ap.add_argument("--eval-file", default="data/eval.jsonl")
    ap.add_argument("--out", default=None, help="write metrics+records JSON here")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N rows (fast smoke check; SKEWED -- the eval "
                         "set is only balanced at its full 72)")
    ap.add_argument("--per-class", type=int, default=None,
                    help="N tickets per terminal tool -- balanced subset, "
                         "preferred over --limit for a shorter real run "
                         "(e.g. 6 -> 36 tickets, still 6 classes)")
    ap.add_argument("--max-turns", type=int, default=6)
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.eval_file).open(encoding="utf-8")]
    if args.per_class:
        rows = take_per_class(rows, args.per_class)
        print(f"[eval] balanced subset: {len(rows)} tickets, "
              f"{args.per_class} per terminal tool")
    elif args.limit:
        rows = rows[:args.limit]
        skew = Counter(r["terminal_tool"] for r in rows)
        print(f"[eval] --limit {args.limit}: {len(rows)} tickets, "
              f"{len(skew)}/6 classes {dict(skew)}")
        print("[eval] NOTE: unbalanced slice -- use --per-class for a "
              "comparable subset number.")

    revision = model_revision_for(args.model_id, args.model_revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision)
    # CPU has no native bf16 matmul kernel, so bf16 falls back to slow
    # emulation -- float32 is the native (faster) path on CPU. On GPU keep
    # bf16 (native kernels, half the memory). Greedy decode, so validate
    # metrics are unchanged vs the bf16 run before relying on this.
    on_gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=revision,
        use_safetensors=True,
        dtype=torch.bfloat16 if on_gpu else torch.float32,
        device_map="auto" if on_gpu else None)
    if args.adapter:
        from peft import PeftModel
        if not (Path(args.adapter) / "adapter_config.json").exists():
            sys.exit(f"[eval] no adapter found at '{args.adapter}' -- did the "
                     "training run complete? (Prevents a confusing 401 while "
                     "PEFT tries to resolve the path as a Hub repo id.)")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    conversations, errors, n_calls_total = [], [], 0
    for i, row in enumerate(rows, 1):
        conv, _ = run_episode(model, tokenizer, row["prompt"],
                              max_turns=args.max_turns, errors=errors)
        conversations.append(conv)
        if i % 10 == 0 or i == len(rows):
            print(f"[eval] {i}/{len(rows)} tickets")

    metrics, records = evaluate(rows, conversations)
    n_calls_total = sum(r["n_calls"] for r in records)
    metrics["failed_call_rate"] = (round(len(errors) / n_calls_total, 3)
                                  if n_calls_total else 0.0)

    label = f"{args.model_id}" + (f" + {args.adapter}" if args.adapter
                                  else " (base)")
    print(f"\n== {label} ==")
    for key, val in metrics.items():
        print(f"  {key:>24}: {val}")

    # Training logs failure_frequency but not WHAT failed. Group the actual
    # errors so the fix is obvious: wrong keyword vs missing required arg.
    if errors:
        print(f"\n-- failed tool calls: {len(errors)}/{n_calls_total} "
              f"({metrics['failed_call_rate']:.0%}) --")
        grouped = Counter()
        for err in errors:
            kind = ("missing required" if "missing" in err["error"]
                    else "unexpected keyword" if "unexpected" in err["error"]
                    else "unknown tool")
            grouped[(err["tool"], kind, tuple(sorted(err["args"])))] += 1
        for (tool, kind, argnames), count in grouped.most_common(12):
            print(f"  {count:3d}x {tool}({', '.join(argnames) or '-'})  {kind}")
    else:
        print("\n-- no failed tool calls --")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump({"data_license_notice": DATA_LICENSE_NOTICE, "label": label,
                       "metrics": metrics, "records": records}, fh, indent=2)
        print(f"  written -> {args.out}")


if __name__ == "__main__":
    main()
