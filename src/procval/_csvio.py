"""Small CSV reader for the command line: a header row, then data; ``#`` lines are comments."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import numpy.typing as npt

_OTHER_SEPARATORS = ((";", "semicolon"), ("\t", "tab"), ("|", "bar"))


def read_columns(path: Path) -> dict[str, list[str]]:
    """Read a CSV file into ``{column name: list of cell strings}``.

    Lines whose first non-blank character is ``#`` are skipped, so a data file can carry a
    provenance comment. Blank lines are skipped. Every row must have as many cells as the header.
    The file is read as UTF-8 with an optional byte order mark. Only commas separate cells: a
    one-column header that contains a semicolon, tab or bar is reported as an error.
    """
    with path.open(newline="", encoding="utf-8-sig") as handle:
        lines = [ln for ln in handle if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.reader(lines))
    if not rows:
        raise ValueError(f"{path}: no header row")
    header = [h.strip() for h in rows[0]]
    if len(header) == 1:
        found = [name for sep, name in _OTHER_SEPARATORS if sep in header[0]]
        if found:
            raise ValueError(
                f"{path}: the header looks {found[0]}-separated; procval reads comma-separated only"
            )
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column names")
    columns: dict[str, list[str]] = {h: [] for h in header}
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValueError(
                f"{path}: data row {number} has {len(row)} cells, expected {len(header)}"
            )
        for name, cell in zip(header, row, strict=True):
            columns[name].append(cell.strip())
    return columns


def column(columns: dict[str, list[str]], name: str) -> list[str]:
    """Return one column or raise ``ValueError`` naming the available ones."""
    if name not in columns:
        raise ValueError(f"no column {name!r}; columns are {', '.join(columns)}")
    return columns[name]


def floats(cells: list[str], name: str) -> npt.NDArray[np.float64]:
    """Parse a column of numbers; an empty or non-numeric cell is an error."""
    try:
        return np.array([float(c) for c in cells], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"column {name!r}: {exc}") from exc
