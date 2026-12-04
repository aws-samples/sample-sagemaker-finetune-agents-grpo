"""GRPO + LoRA with LIVE TOOL EXECUTION for the SupportDesk triage agent.

The agent works multi-turn: call -> result -> call, so each rollout costs
N forward passes, not 1.

The mechanism is TRL's GRPOTrainer(tools=...): when a completion contains a
tool call, the trainer runs the matching Python function, appends the result
to the conversation, and continues generating until a stop or the turn cap.

This makes `classify` load-bearing -- it is the first observable act of the
policy -- and lets the agent react to what a lookup returned.

Usage:
    python train/train_grpo_sequential.py --epochs 0.3 \
        --output-dir output/sequential_live
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")  # skip TF/Keras3 import path (Studio images)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from src.hf_assets import MODEL_ID, model_revision_for  # noqa: E402
from src.sequential_rewards import make_sequential_reward_fn  # noqa: E402
from src.sequential_tools import TOOL_FUNCTIONS  # noqa: E402


def parse_args():
    """Parse CLI/SageMaker hyperparameters."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--model-revision", default=None,
                    help="Hub commit to load; defaults to the pinned commit in "
                         "src/hf_assets.py for the default model")
    ap.add_argument("--reward-variant", default="gated",
                    choices=["gated", "hacked"],
                    help="hacked = the deliberate reward-hacking demo; any "
                         "terminal counts as resolved and efficiency rewards "
                         "the fewest calls")
    ap.add_argument("--train-file", default=os.environ.get(
        "SM_CHANNEL_TRAIN", "data") + "/train.jsonl")
    ap.add_argument("--output-dir", default=os.environ.get(
        "SM_MODEL_DIR", "output/sequential"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    # 4 not 8: every generation is now multi-turn, so groups cost ~Nx more.
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--per-device-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    # 0.8 not 1.0: the collapse attractor (bare terminal, no classify) sits
    # only +0.262 mean reward below the classify-then-act policy, while
    # per-group reward_std runs 0.11-0.31. Signal ~= noise, so runs of the SAME
    # config have landed on either policy. Narrower sampling shrinks the noise.
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--warmup-ratio", type=float, default=0.1,
                    help="fraction of steps spent ramping the LR; 0 means the "
                         "peak 2e-5 lands on a still-random policy")
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--max-turns", type=int, default=6,
                    help="cap on tool-call rounds per rollout")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--save-steps", type=int, default=108,
                    help="checkpoint interval in optimizer steps; steps per "
                         "epoch = rows x num-generations / (batch x "
                         "grad-accum), e.g. 216 at 432 rows, 8 generations, "
                         "batch 16, grad-accum 1")
    ap.add_argument("--subset", type=int, default=0,
                    help="train on only the first N rows (0 = all); "
                         "sequential rollouts are slow -- start small")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def build_config(args):
    """GRPOConfig, passing max-turns only if this TRL version supports it."""
    import inspect

    kwargs = dict(
        output_dir=args.output_dir,
        # Pin the Hub commit and load safetensors weights only. GRPOTrainer
        # passes these to from_pretrained when `model` is a model id; dtype is
        # left at TRL's default (float32 master weights, bf16 autocast below).
        model_init_kwargs={"revision": args.model_revision,
                           "use_safetensors": True},
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        temperature=args.temperature,
        max_completion_length=args.max_completion_length,
        bf16=True,
        logging_steps=2,
        # Checkpoint each epoch-ish so ONE run yields several evaluable models.
        # Without this, a 4-epoch run is a single data point and there is no way
        # to tell "still improving" from "converged then drifted".
        save_strategy="steps",
        save_steps=args.save_steps,
        report_to="none",
        seed=args.seed,
    )
    valid = set(inspect.signature(GRPOConfig.__init__).parameters)

    # LR warmup: trl 1.9.2's GRPOConfig does NOT accept warmup_ratio (it is a
    # TrainingArguments field this version does not forward), so passing it
    # unconditionally fails with TypeError. Prefer warmup_ratio, fall back to
    # warmup_steps, and carry on without warmup if neither exists.
    if args.warmup_ratio > 0:
        if "warmup_ratio" in valid:
            kwargs["warmup_ratio"] = args.warmup_ratio
            print(f"[train] LR warmup_ratio={args.warmup_ratio}")
        elif "warmup_steps" in valid:
            # Resolve the ratio against the real step count so behaviour matches.
            n_rows = args.subset or 432
            per_step = max(1, (args.per_device_batch_size * args.grad_accum)
                           // max(1, args.num_generations))
            total = max(1, int(args.epochs * n_rows / per_step))
            steps = max(1, int(args.warmup_ratio * total))
            kwargs["warmup_steps"] = steps
            print(f"[train] LR warmup_steps={steps} "
                  f"(~{args.warmup_ratio:.0%} of ~{total} steps)")
        else:
            print("[train] NOTE: this TRL exposes no warmup knob; "
                  "the peak LR lands on step 1")

    # TRL renamed / introduced this across versions -- set it only if present.
    for name in ("max_tool_calling_iterations", "max_turns"):
        if name in valid:
            kwargs[name] = args.max_turns
            print(f"[train] turn cap via GRPOConfig.{name}={args.max_turns}")
            break
    else:
        print("[train] NOTE: this TRL exposes no turn cap; "
              "max_completion_length is the only bound")
    return GRPOConfig(**kwargs)


def main():
    """Train with live tool execution and save the adapter + metric history."""
    args = parse_args()
    args.model_revision = model_revision_for(args.model_id, args.model_revision)
    print(f"[train] model {args.model_id} @ {args.model_revision or 'default branch'}")

    dataset = Dataset.from_json(args.train_file)
    if args.subset:
        dataset = dataset.select(range(min(args.subset, len(dataset))))

    # The prompt must describe the workflow, not demand a JSON plan -- a
    # format instruction would suppress native tool calls and flatten the
    # reward to 0 (see sequential_tools.SEQUENTIAL_SYSTEM_PROMPT).
    assert "JSON array" not in dataset[0]["prompt"][0]["content"], (
        "train file carries a legacy plan-format prompt; rebuild it with "
        "python -m src.dataset_builder")

    print(f"[train] {len(dataset)} prompts | live tool execution "
          f"| variant={args.reward_variant}")
    print(f"[train] tools: {[f.__name__ for f in TOOL_FUNCTIONS]}")
    print("[train] system prompt:")
    print("        " + dataset[0]["prompt"][0]["content"].splitlines()[0])
    print("[train] user turn:")
    print("        " + dataset[0]["prompt"][-1]["content"][:110].replace("\n", " "))

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    # Load the tokenizer at the same pinned commit. (GRPOTrainer would otherwise
    # load it from the default branch; these are the settings it uses.)
    processing_class = AutoProcessor.from_pretrained(
        args.model_id, revision=args.model_revision,
        truncation_side="left", padding_side="left")

    trainer = GRPOTrainer(
        model=args.model_id,
        processing_class=processing_class,
        args=build_config(args),
        train_dataset=dataset,
        reward_funcs=make_sequential_reward_fn(args.reward_variant),
        peft_config=peft_config,
        tools=TOOL_FUNCTIONS,   # <-- TRL executes these during each rollout
    )
    trainer.train()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    if trainer.processing_class is not None:
        trainer.processing_class.save_pretrained(str(out))
    with (out / "log_history.json").open("w") as fh:
        json.dump(trainer.state.log_history, fh, indent=2)
    with (out / "run_config.json").open("w") as fh:
        json.dump({**vars(args), "variant": "sequential"}, fh, indent=2)
    print(f"[train] adapter + logs saved to {out}")


if __name__ == "__main__":
    main()
