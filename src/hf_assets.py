"""Pinned Hugging Face assets used by this sample.

Every download from the Hugging Face Hub is pinned to a specific commit, so
the sample stays reproducible and an upstream change to the model or dataset
repo cannot silently change what you train on. To move to a newer upstream
version, review the change on the Hub and update the commit hash here.
"""

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

BITEXT_DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
BITEXT_REVISION = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"


def model_revision_for(model_id: str, revision: str | None = None) -> str | None:
    """Return the revision to load for `model_id`.

    An explicit `revision` always wins. Otherwise the default model gets its
    pinned commit, and any other model id (your own choice) loads its default
    branch, which you should pin yourself.
    """
    if revision:
        return revision
    return MODEL_REVISION if model_id == MODEL_ID else None
