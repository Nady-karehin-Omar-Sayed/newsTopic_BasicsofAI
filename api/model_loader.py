import logging
import os
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("distilbert", "bert", "roberta", "albert", "electra", "deberta")
MODEL_ROOTS = (
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "notebooks" / "models",
)

TRUTHY = {"1", "true", "yes", "on"}


def resolve_model_dir(name: str) -> Path:
    """Return the first existing model directory for ``name``.

    The canonical location is ``models/<name>`` at the repository root, but
    models trained from within the ``notebooks`` directory are saved to
    ``notebooks/models/<name>``. Both are accepted.
    """
    for root in MODEL_ROOTS:
        candidate = root / name
        if (candidate / "config.json").exists():
            return candidate
    return MODEL_ROOTS[0] / name


MODEL_DIRS = {name: resolve_model_dir(name) for name in MODEL_NAMES}


def _allow_partial() -> bool:
    """Development switch: start with whatever models exist instead of failing."""
    return os.getenv("AGNEWS_ALLOW_PARTIAL", "").strip().lower() in TRUTHY


def _resolve_device() -> torch.device:
    """Honour AGNEWS_DEVICE (e.g. "cpu" or "cuda") and otherwise auto-detect."""
    requested = os.getenv("AGNEWS_DEVICE", "").strip()
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_all_models() -> Dict[str, dict]:
    """Load every fine-tuned model once during FastAPI startup.

    By default the service refuses to start unless all six model directories
    exist, because the assignment requires all selected models to be loaded at
    startup. Set ``AGNEWS_ALLOW_PARTIAL=1`` for local development with only a
    subset of the models available.
    """
    allow_partial = _allow_partial()
    device = _resolve_device()

    missing = [
        (name, path)
        for name, path in MODEL_DIRS.items()
        if not (path / "config.json").exists()
    ]

    if missing and not allow_partial:
        details = "\n".join(
            f"  - {name}: " + " | ".join(str(root / name) for root in MODEL_ROOTS)
            for name, _ in missing
        )
        raise FileNotFoundError(
            f"Missing {len(missing)} fine-tuned model(s): "
            f"{', '.join(name for name, _ in missing)}.\n"
            f"Checked these locations:\n{details}\n"
            "Train/save all six models before starting the API, or set "
            "AGNEWS_ALLOW_PARTIAL=1 to start with the models that exist."
        )

    if missing:
        logger.warning(
            "AGNEWS_ALLOW_PARTIAL=1: starting without %s",
            ", ".join(name for name, _ in missing),
        )

    loaded = {}
    for name, path in MODEL_DIRS.items():
        if (name, path) in missing:
            continue
        logger.info("Loading model '%s' from %s", name, path)
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
        model.to(device)
        model.eval()
        loaded[name] = {"tokenizer": tokenizer, "model": model, "device": device}

    logger.info("Loaded %d model(s) on %s", len(loaded), device)
    return loaded
