# Pre-baked eval results

**Data license notice:** these files contain ticket text **modified** from the
Bitext customer-support dataset
([bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), by Bitext).
That data is licensed under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/),
not MIT-0. See [DATA_LICENSE.md](../../DATA_LICENSE.md) for what was changed.

| File | Agent evaluated |
|---|---|
| `seq_base.json` | base Qwen2.5-0.5B-Instruct, no adapter |
| `seq_gated.json` | fine-tuned with the gated reward |
| `seq_hacked.json` | fine-tuned with the hacked reward |

Each file has `metrics` (aggregate scores) and `records` (one entry per eval
ticket: ticket text, intent, expected action, tool calls made, reward).
Numbers are summarized in [RESULTS.md](../../RESULTS.md).
