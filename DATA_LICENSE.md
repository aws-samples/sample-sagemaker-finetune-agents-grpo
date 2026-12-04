# Data license (Bitext-derived data)

The **code** in this repository is licensed under MIT-0 (see [LICENSE](LICENSE)).
The **Bitext-derived data** listed below is **not** covered by MIT-0. It is
licensed under the
[Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0)](https://cdla.dev/sharing-1-0/).

## Source and attribution

Data provider: **Bitext** (https://www.bitext.com)

Source dataset:
[bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
licensed under CDLA-Sharing-1.0.

## Files that contain Bitext-derived data

- `artifacts/results/seq_base.json`
- `artifacts/results/seq_gated.json`
- `artifacts/results/seq_hacked.json`
- Ticket text shown in the saved outputs of
  `notebooks/01_run_the_agent_sequential.ipynb` and
  `notebooks/02_reward_design_sequential.ipynb`

The train/eval split itself (`data/`) is not distributed. It is built on your
machine from the source dataset by notebook 01 or `python -m src.dataset_builder`,
and the same terms apply to it.

## Modification notice

These files contain **modified** versions of Bitext rows. We:

1. replaced Bitext `{{placeholder}}` entities with synthetic values (for
   example, fake order and customer IDs);
2. wrapped each ticket in this sample's system prompt and user-turn format;
3. added annotations: each Bitext intent is mapped to a support workflow
   (expected tool calls and resolving action) from `src/agent_task.py`;
4. added model outputs (tool-call sequences) from Qwen2.5-0.5B-Instruct and
   the base and fine-tuned agents, plus reward scores computed by
   `src/sequential_rewards.py`.

## License text

The full CDLA-Sharing-1.0 agreement is available at
https://cdla.dev/sharing-1-0/. If you redistribute these files or data derived
from them, you must do so under CDLA-Sharing-1.0, keep this attribution, and
note any further changes you make.
