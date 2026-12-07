"""ai_loto - AI-powered Loto 6 prediction system."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config import load_config as load_config

__version__ = "0.1.0"
__author__ = "lotomania4545"
__all__ = ["load_config"]


def __getattr__(name: str):
    if name == "load_config":
        from src.config import load_config

        globals()[name] = load_config
        return load_config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
