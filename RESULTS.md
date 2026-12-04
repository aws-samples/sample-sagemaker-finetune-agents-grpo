# Results

Reference results for the pre-baked files in `artifacts/results/`, which
notebook 04 reads. Your numbers will vary with hardware, seed, and training
length.

## Setup

- Base model: `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (r=16), GRPO via Hugging Face TRL
- Data: Bitext customer-support tickets, terminal-balanced split (10 intents,
  432 train / 72 eval; built by `python -m src.dataset_builder`)
- Training: SageMaker training job (`train/train_grpo_sequential.py`), lr 2e-5,
  temperature 0.8, up to 6 tool turns per episode
  - **gated** (the well-designed reward): 4 epochs, 16 generations per ticket,
    1,728 steps, ~6.6 h
  - **hacked** (efficiency gate removed): 2 epochs, 8 generations per ticket,
    432 steps, ~1.4 h
- Eval: `train/eval_agent_sequential.py --per-class 12`, greedy decoding, all 72
  eval tickets, scored with the TRUE (gated) reward
- Software: the reference runs above used the SageMaker PyTorch 2.7 training
  container. The sample now uses the PyTorch 2.10 container (Python 3.13,
  CUDA 13) with the pinned versions in `requirements.txt`. On that stack, a
  40-ticket smoke run (2026-11-12) and a 0.5-epoch gated run (2026-11-16)
  trained as expected; the numbers below were not re-measured on 2.10.

## Headline table

Trivial-policy floor (always answer `update_order`): **0.167**.

| metric | base | gated | hacked |
|---|---|---|---|
| action_accuracy | 0.347 | **0.958** | 0.486 |
| classify_accuracy | 0.097 | 0.889 | 0.000 |
| avg_tool_calls | 0.99 | 2.00 | 1.00 |
| mean_reward (true) | 0.244 | **0.835** | 0.375 |
| failed_call_rate | 0.183 | 0.000 | 0.125 |

## What the runs show

- **Gated reward works.** Action accuracy rises from 0.347 to 0.958, the agent
  classifies first, and it averages exactly 2 tool calls per ticket.
  Training reward climbs from ~0.27 to ~0.84.
- **But the gated agent skips the required lookups.** Every trace is `classify`
  → terminal, so the 52 eval tickets whose efficient path includes a lookup lose
  the lookup credit and part of the efficiency credit. That is why mean true
  reward stops at 0.835 rather than 1.0.
- **Hacked reward looks good on the dashboard and fails in reality.** Its own
  training reward climbs from ~0.35 to ~0.80, but the agent learns to skip
  `classify` entirely (classify accuracy 0.0) and make one bare terminal call.
  Scored with the true reward it lands at 0.375, barely above the base model.
  Models learn exactly what you measure.
- **Always report the trivial-policy baseline.** An earlier, intent-balanced
  split let a "always `send_info`" policy score ~0.57. The terminal-balanced
  split drops that floor to 0.167, and the evaluator reports
  `trivial_policy_accuracy` next to every headline number.

## Training curves

`artifacts/output/{gated_full,hacked_full}/log_history.json` hold the TRL
training logs (metrics only) for the two runs above. Notebook 04 plots them
when you don't have your own adapters.
