import warnings
from importlib.metadata import PackageNotFoundError, version

warnings.filterwarnings("ignore", module="torchaudio")
warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message="invalid escape sequence",
    module="pydub.utils",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="torch.distributed.algorithms.ddp_comm_hooks",
)

try:
    __version__ = version("omnivoice")
except PackageNotFoundError:
    __version__ = "0.0.0"


def __getattr__(name: str):
    if name in ("OmniVoice", "OmniVoiceConfig", "OmniVoiceGenerationConfig"):
        from omnivoice.models.omnivoice import (
            OmniVoice,
            OmniVoiceConfig,
            OmniVoiceGenerationConfig,
        )
        globals()["OmniVoice"] = OmniVoice
        globals()["OmniVoiceConfig"] = OmniVoiceConfig
        globals()["OmniVoiceGenerationConfig"] = OmniVoiceGenerationConfig
        return globals()[name]
    raise AttributeError(f"module 'omnivoice' has no attribute {name!r}")


__all__ = ["OmniVoice", "OmniVoiceConfig", "OmniVoiceGenerationConfig"]
