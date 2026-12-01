"""procval: statistics for manufacturing process validation. Not regulatory advice."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("procval")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0+unknown"

__all__ = ["__version__"]
