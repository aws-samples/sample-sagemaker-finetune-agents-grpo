"""Build the SupportDesk training/eval dataset.

Primary source: the open Bitext customer-support dataset (HuggingFace,
CDLA-Sharing-1.0) -- 26,872 tickets labeled with category + intent across
27 intents. We fill its {{Entity}} placeholders with synthetic values and
attach ground-truth workflow labels from src.agent_task.POLICY.

Offline fallback: a small synthetic ticket generator (used when the Hugging
Face Hub is unreachable, and enables dependency-free local tests).

Output: train.jsonl / eval.jsonl rows with columns
    prompt (chat messages for native tool calling), intent, category,
    terminal_tool, order_id, optimal_calls, required_reads, ticket_text
"""

import argparse
import json
import random
import re
from pathlib import Path

from src.agent_task import DEFAULT_POLICY, POLICY
from src.hf_assets import BITEXT_DATASET, BITEXT_REVISION  # pinned Hub commit
from src.sequential_tools import build_prompt

_ENTITY_FILL = {
    "Order Number": None,  # filled with the row's synthetic order id
    "Invoice Number": "INV-{oid}",
    "Refund Amount": "$59.99",
    "Money Amount": "$59.99",
    "Delivery City": "Toronto",
    "Delivery Country": "Canada",
    "Client First Name": "Alex",
    "Client Last Name": "Rivera",
}

_SYNTH_TEMPLATES = {
    "cancel_order": ["please cancel order {oid}", "I need to cancel purchase {oid} asap"],
    "get_refund": ["i want my money back for order {oid}", "requesting a refund on {oid}"],
    "track_order": ["where is my order {oid}?", "status of order {oid} please"],
    "track_refund": ["any update on my refund for {oid}?"],
    "payment_issue": ["my card was charged twice on order {oid}", "payment failed but order {oid} shows pending"],
    "complaint": ["this is the worst service I have ever experienced", "I want to file a complaint about my last interaction"],
    "contact_human_agent": ["let me talk to a real person", "human agent NOW please"],
    "check_refund_policy": ["what is your refund policy?"],
    "check_payment_methods": ["what payment methods do you accept?"],
    "delivery_options": ["what delivery options do you offer?"],
    "delivery_period": ["how long until order {oid} arrives?"],
    "check_invoice": ["can you check invoice details for order {oid}?"],
    "get_invoice": ["send me a copy of the invoice for {oid}"],
    "create_account": ["how do I sign up for an account?"],
    "delete_account": ["I want my account permanently deleted"],
    "edit_account": ["I need to update my email on my profile"],
    "switch_account": ["how do I switch to my business profile?"],
    "recover_password": ["I forgot my password, help"],
    "registration_problems": ["the signup page keeps erroring out"],
    "newsletter_subscription": ["unsubscribe me from the newsletter"],
    "change_order": ["I ordered the wrong size on {oid}, change it to a large"],
    "place_order": ["how do I place an order on your site?"],
    "check_cancellation_fee": ["is there a fee if I cancel my subscription?"],
    "change_shipping_address": ["ship order {oid} to my new address instead"],
    "set_up_shipping_address": ["I want to save a default shipping address"],
    "contact_customer_service": ["what are your support hours?"],
    "review": ["just wanted to say the new app update is great"],
}


def _fill_entities(text: str, order_id: str) -> str:
    """Replace Bitext {{Entity}} placeholders with concrete synthetic values."""
    def sub(match):
        name = match.group(1).strip()
        fill = _ENTITY_FILL.get(name)
        if name == "Order Number":
            return order_id
        if fill:
            return fill.format(oid=order_id)
        return name.lower()  # generic: '{{Online Company Portal Info}}' -> plain words
    return re.sub(r"\{\{([^}]+)\}\}", sub, text)


def _row(ticket_text: str, intent: str, rng: random.Random) -> dict:
    """Assemble one dataset row with ground-truth labels."""
    policy = POLICY.get(intent, DEFAULT_POLICY)
    order_id = str(rng.randint(10000, 99999))
    customer_id = f"C-{rng.randint(100, 9999)}"
    text = _fill_entities(ticket_text, order_id)
    return {
        "prompt": build_prompt(text, customer_id, order_id),
        "ticket_text": text,
        "intent": intent,
        "category": policy.category,
        "terminal_tool": policy.terminal,
        "order_id": order_id,
        "optimal_calls": policy.optimal_calls,
        "required_reads": list(policy.reads),
    }


def terminal_balanced_allocation(n_per_terminal: int,
                                 intents_per_terminal: int = 0) -> dict:
    """Per-intent ticket counts such that each TERMINAL action class gets an
    equal share (~n_per_terminal tickets), split evenly among its intents.

    Why: 15/27 intents terminate in send_info, so intent-balanced sampling
    lets a trivial "always send_info" policy score ~0.57 action accuracy --
    which is exactly what the first gated training run collapsed to.
    Terminal-balancing pushes the trivial-policy score down to ~1/6.

    Args:
        n_per_terminal: tickets allocated to each terminal action class.
        intents_per_terminal: cap on intents per terminal (0 = all). Capping
            narrows task breadth so each intent gets more repetitions --
            the difficulty knob for small training budgets.
    """
    by_terminal = {}
    for intent, pol in POLICY.items():
        by_terminal.setdefault(pol.terminal, []).append(intent)
    alloc = {}
    for _terminal, intents in sorted(by_terminal.items()):
        intents = sorted(intents)
        if intents_per_terminal > 0:
            intents = intents[:intents_per_terminal]
        base, extra = divmod(n_per_terminal, len(intents))
        for i, intent in enumerate(intents):
            alloc[intent] = base + (1 if i < extra else 0)
    return alloc


def build_synthetic(alloc: dict, seed: int = 7) -> list:
    """Offline fallback: templated synthetic tickets per the allocation."""
    rng = random.Random(seed)
    rows = []
    for intent, n in alloc.items():
        templates = _SYNTH_TEMPLATES.get(intent)
        if not templates:
            continue
        for _ in range(n):
            oid = str(rng.randint(10000, 99999))
            text = rng.choice(templates).format(oid=oid)
            rows.append(_row(text, intent, rng))
    rng.shuffle(rows)
    return rows


def build_from_bitext(alloc: dict, seed: int = 7) -> list:
    """Terminal-balanced sample from Bitext (requires `datasets` + network)."""
    from datasets import load_dataset  # lazy: keeps core importable offline

    rng = random.Random(seed)
    data = load_dataset(BITEXT_DATASET, split="train", revision=BITEXT_REVISION)
    by_intent = {}
    for ex in data:
        by_intent.setdefault(ex["intent"], []).append(ex["instruction"])
    rows = []
    for intent, texts in sorted(by_intent.items()):
        n = alloc.get(intent, 0)
        rng.shuffle(texts)
        for text in texts[:n]:
            rows.append(_row(text, intent, rng))
    rng.shuffle(rows)
    return rows


def main():
    """CLI: build terminal-balanced train/eval jsonl splits."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--n-train-per-terminal", type=int, default=72)
    ap.add_argument("--n-eval-per-terminal", type=int, default=12)
    ap.add_argument("--intents-per-terminal", type=int, default=2,
                    help="cap intents per terminal (0=all 27; default 2 -> "
                         "10-intent task used for the reference results "
                         "in RESULTS.md)")
    ap.add_argument("--synthetic", action="store_true",
                    help="skip Bitext, use the offline generator")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    alloc = terminal_balanced_allocation(
        args.n_train_per_terminal + args.n_eval_per_terminal,
        intents_per_terminal=args.intents_per_terminal)
    if args.synthetic:
        rows = build_synthetic(alloc, seed=args.seed)
    else:
        try:
            rows = build_from_bitext(alloc, seed=args.seed)
        except Exception as err:  # network/hub failure -> offline insurance
            print(f"[dataset] Bitext unavailable ({err}); using synthetic fallback")
            rows = build_synthetic(alloc, seed=args.seed)

    # per-TERMINAL split so eval keeps the balanced action classes
    train, evald, seen = [], [], {}
    for row in rows:
        k = seen.get(row["terminal_tool"], 0)
        (evald if k < args.n_eval_per_terminal else train).append(row)
        seen[row["terminal_tool"]] = k + 1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("eval", evald)):
        path = out / f"{name}.jsonl"
        with path.open("w") as fh:
            for row in split:
                fh.write(json.dumps(row) + "\n")
        print(f"[dataset] wrote {len(split)} rows -> {path}")


if __name__ == "__main__":
    main()
