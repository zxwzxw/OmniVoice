from __future__ import annotations

import os
from pathlib import Path


def _repo_root(anchor_file: str | Path) -> Path:
    return Path(anchor_file).resolve().parents[2]


def get_local_cache_root(anchor_file: str | Path) -> Path:
    override = os.getenv("OMNIVOICE_CACHE_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    return _repo_root(anchor_file) / "local" / "cache"


def get_local_cache_paths(anchor_file: str | Path) -> dict[str, Path]:
    root = get_local_cache_root(anchor_file)
    huggingface = Path(os.getenv("HF_HOME", "")).expanduser() if os.getenv("HF_HOME") else root / "huggingface"
    huggingface_hub = Path(os.getenv("HUGGINGFACE_HUB_CACHE", "")).expanduser() if os.getenv("HUGGINGFACE_HUB_CACHE") else huggingface / "hub"
    transformers = Path(os.getenv("TRANSFORMERS_CACHE", "")).expanduser() if os.getenv("TRANSFORMERS_CACHE") else huggingface / "transformers"
    torch = Path(os.getenv("TORCH_HOME", "")).expanduser() if os.getenv("TORCH_HOME") else root / "torch"
    whisper = Path(os.getenv("OMNIVOICE_WHISPER_CACHE", "")).expanduser() if os.getenv("OMNIVOICE_WHISPER_CACHE") else root / "whisper"
    gradio = Path(os.getenv("GRADIO_TEMP_DIR", "")).expanduser() if os.getenv("GRADIO_TEMP_DIR") else root / "gradio"
    return {
        "root": root,
        "gradio": gradio,
        "huggingface": huggingface,
        "huggingface_hub": huggingface_hub,
        "transformers": transformers,
        "torch": torch,
        "whisper": whisper,
    }


def configure_local_cache_env(anchor_file: str | Path, *, create_dirs: bool = True) -> dict[str, str]:
    paths = get_local_cache_paths(anchor_file)
    env_defaults = {
        "GRADIO_TEMP_DIR": paths["gradio"],
        "HF_HOME": paths["huggingface"],
        "HUGGINGFACE_HUB_CACHE": paths["huggingface_hub"],
        "TRANSFORMERS_CACHE": paths["transformers"],
        "TORCH_HOME": paths["torch"],
        "OMNIVOICE_WHISPER_CACHE": paths["whisper"],
    }
    applied: dict[str, str] = {}
    for key, path in env_defaults.items():
        if create_dirs:
            path.mkdir(parents=True, exist_ok=True)
        if not os.getenv(key):
            os.environ[key] = str(path)
        applied[key] = os.environ[key]
    return applied
