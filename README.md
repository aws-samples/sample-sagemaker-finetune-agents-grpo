# Fine-tune agents for multi-turn tool use with GRPO on Amazon SageMaker AI

Companion sample for the AWS blog post *Fine-tune agents for multi-turn tool
use with GRPO on Amazon SageMaker AI*. It shows how to train a tool-using
agent ("SupportDesk") to make better decisions with reward-based fine-tuning
(GRPO + LoRA, Hugging Face TRL) on Amazon SageMaker AI.

**Who this is for:** teams who want to run their own training with
open-source tooling on an open-weight model, with a reward they fully
control. If you prefer a managed approach, review the model customization
capabilities built into Amazon SageMaker AI first.

> **Note:** This is sample code, for non-production usage. Work with your
> security and legal teams to meet your organizational requirements before
> deployment.

## The scenario

A customer-support triage agent (Qwen2.5-0.5B-Instruct) reads a ticket and
**executes tools turn by turn**: classify → minimal lookups → one terminal
action (refund / cancel / escalate / info / ...). TRL's
`GRPOTrainer(tools=...)` runs each call the agent emits and feeds the result
back into the conversation, so the reward scores the *executed* trace, not a
promise of one. Ground truth comes from a per-intent policy table over the
open **Bitext** customer-support dataset (26,872 labeled tickets, 27 intents,
CDLA-Sharing-1.0), balanced by terminal action class (72 train / 12 eval
tickets per terminal).

## Reward design (the core lesson)

`format 0.15 + classify 0.20 + action 0.40 + efficiency 0.25` — and the
efficiency bonus is **gated on a correct terminal action**.

`--reward-variant hacked` removes the gate and pays for any terminal action:
the optimal policy becomes one bare terminal call per ticket — training reward
soars, real accuracy collapses. Reward hacking, reproduced on purpose.

## Repo map

| Path | What |
|---|---|
| `src/agent_task.py` | the per-intent ground-truth policy table |
| `src/sequential_tools.py` | the ten executable tools (deterministic fake backend) + the prompt |
| `src/sequential_rewards.py` | gated + hacked reward variants (TRL-compatible) |
| `src/dataset_builder.py` | Bitext → labeled tickets (synthetic offline fallback) |
| `src/hf_assets.py` | the pinned Hugging Face commits for the model and dataset |
| `data/` | train/eval split, generated (not committed) by notebook 01 or `python -m src.dataset_builder` |
| `train/train_grpo_sequential.py` | GRPO+LoRA entry point (standalone or SageMaker script mode) |
| `train/eval_agent_sequential.py` | before/after eval: runs the real multi-turn loop |
| `artifacts/results/` | pre-baked base / gated / hacked evals (Bitext-derived data, CDLA-Sharing-1.0) |
| `artifacts/output/` | training-metric logs (`log_history.json`) from the reference gated and hacked runs, read by notebook 04 |
| `DATA_LICENSE.md` | license, attribution and modification notice for Bitext-derived data |
| `notebooks/01_run_the_agent_sequential.ipynb` | **start here** — dataset + baseline traces (notebooks 02-04 follow) |
| `RESULTS.md` | reference results for the pre-baked eval files |
| `tests/` | dependency-free tests: `python3 tests/test_core.py` etc. |

## Quick start (SageMaker Studio)

1. Upload/clone this repo into a JupyterLab space (GPU space ml.g5.xlarge+ to
   train in-notebook, else any space + the ml.g5.2xlarge training-job cell).
2. Open `notebooks/01_run_the_agent_sequential.ipynb`.
3. Run notebooks 1 - 4 in sequence.

## Third-party model and dataset

This sample does not include any model weights or dataset files. Running it
downloads the following from Hugging Face, pinned to the commits in
`src/hf_assets.py`; review and comply with their licenses before use:

| Asset | Used for | License |
|---|---|---|
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | base model, fine-tuned with LoRA | [Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE) |
| [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | customer-support tickets for the train/eval split | [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) |

The Bitext dataset includes some deliberately informal and offensive language
(for example, profanity) to reflect real customer messages; a few example
tickets in `artifacts/results/` and the notebook outputs contain it.

**Bitext-derived data in this repo is licensed under CDLA-Sharing-1.0, not
MIT-0.** The eval results in `artifacts/results/` and the ticket text in the
saved outputs of notebooks 01 and 02 contain modified Bitext rows. See
[DATA_LICENSE.md](DATA_LICENSE.md) for the attribution, the list of changes
we made, and the license terms.

## Security considerations

This sample is built for learning, not production. Before you adapt it for real
workloads, review the following with your security team.

- **Execution role.** Notebook 03 uses the execution role of your SageMaker
  Studio space (`sagemaker.get_execution_role()`), which often has broad
  permissions such as `AmazonSageMakerFullAccess`. For anything beyond a demo,
  create a least-privilege role for the training job: read access to the
  training data prefix, write access to the output prefix, and permission to
  write CloudWatch logs and pull the training image. See
  [SageMaker execution roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html).
- **Encryption.** By default the job uses the `sagemaker-<region>-<account-id>`
  bucket with Amazon S3 managed encryption. To use your own AWS KMS key, set
  `volume_kms_key` (training volume) and `output_kms_key` (model artifact) on
  the estimator, and enable default KMS encryption on the bucket. The
  estimator cell in notebook 03 shows these settings as comments.
- **Network.** The training job downloads the model, the dataset, and Python
  packages from the internet. To run it in your VPC, set `subnets` and
  `security_group_ids`. To block internet access entirely, set
  `enable_network_isolation=True`; you then need to stage the model, the
  dataset, and the Python packages in Amazon S3 (or a private repository)
  first and point the code at them.
- **Source upload.** Notebook 03 uploads the repository folder
  (`source_dir="."`) to Amazon S3 for the training job. Keep credentials and
  other secrets out of this folder.
- **Third-party assets.** The model and dataset are downloaded from Hugging Face
  at pinned commits (`src/hf_assets.py`), weights are loaded from
  `safetensors` files only, and `trust_remote_code` is never enabled. Python
  dependencies are pinned in `requirements.txt`. Review upstream changes before
  you move any of these pins.
- **Model output.** The fine-tuned model is a small demonstration model. It can
  pick the wrong action, and notebook 04 shows how a model can score well on a
  flawed reward while behaving badly. Do not use it to act on real customer
  requests. Ticket text from the Bitext dataset can contain offensive language.
- **Clean up.** The training job stops when it finishes. When you are done,
  delete the training data and model artifacts the notebooks wrote to Amazon S3
  (prefixes `supportdesk-grpo-seq/` and `pytorch-training-<timestamp>/` in the
  default bucket), and stop or delete your JupyterLab space.

## Project Contributors

- Samantha Stuart, Data Scientist
- Dr. Dilshad Raihan Akkam Veettil, Sr. Data Scientist
- Linda Wang, Associate AI/ML Delivery Consultant
- Andrei Ivanovic, Data Scientist
- Ankit Goyal, Applied Scientist
- Dr. Jayeeta Ghosh, Sr. Data Scientist
- Maria Masood, AI/ML Delivery Consultant
- Nick Biso, Sr. Machine Learning Engineer
- Raju Patil, Sr. Data Scientist

## Security

This is sample code, for non-production usage. See
[Security considerations](#security-considerations) above before adapting it.

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.

Exception: Bitext-derived data files are licensed under CDLA-Sharing-1.0. See
[DATA_LICENSE.md](DATA_LICENSE.md).
