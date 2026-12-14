"""Loading utilities for the official WiLI-2018 text partitions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Literal


WiliPartitionName = Literal["train", "test"]


class WiliDatasetError(ValueError):
    """Raised when a WiLI-2018 source partition is invalid or unreadable."""


@dataclass(frozen=True, slots=True)
class WiliSample:
    """One original WiLI-2018 text and its language label."""

    sample_id: str
    text: str
    label: str


@dataclass(frozen=True, slots=True)
class WiliPartition:
    """An official WiLI-2018 partition in its original record order."""

    name: WiliPartitionName
    samples: tuple[WiliSample, ...]

    def __len__(self) -> int:
        """Return the number of records in the partition."""
        return len(self.samples)

    def __iter__(self) -> Iterator[WiliSample]:
        """Iterate over the partition's samples in source order."""
        return iter(self.samples)


def _remove_record_terminator(line: str) -> str:
    """Remove one universal newline sequence while preserving all other text."""
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith(("\r", "\n")):
        return line[:-1]
    return line


def _iter_records(path: Path) -> Iterator[str]:
    """Iterate over UTF-8 records without normalizing their contents."""
    try:
        with path.open(mode="r", encoding="utf-8", newline="") as stream:
            for line in stream:
                yield _remove_record_terminator(line)
    except UnicodeDecodeError as exc:
        raise WiliDatasetError(f"File is not valid UTF-8: {path}") from exc
    except OSError as exc:
        raise WiliDatasetError(f"Could not read dataset file: {path}") from exc


def load_wili_partition(
    data_dir: Path | str,
    partition: WiliPartitionName,
) -> WiliPartition:
    """Load one official WiLI-2018 partition from its extracted source files.

    The loader preserves source order, text whitespace, capitalization and
    Unicode content. It removes only the line terminator separating records.
    Stable sample identifiers use the original one-based record position.

    Args:
        data_dir: Directory containing ``x_train.txt``, ``y_train.txt``,
            ``x_test.txt`` and ``y_test.txt``.
        partition: Official source partition, either ``"train"`` or ``"test"``.

    Returns:
        The requested partition with immutable samples in original order.

    Raises:
        ValueError: If ``partition`` is not an official partition name.
        FileNotFoundError: If one or both required source files are missing.
        WiliDatasetError: If files cannot be decoded, records are misaligned,
            or a language label is blank or padded by whitespace.
    """
    if partition not in ("train", "test"):
        raise ValueError(
            f"Invalid WiLI-2018 partition {partition!r}; expected 'train' or 'test'."
        )

    root = Path(data_dir)
    text_path = root / f"x_{partition}.txt"
    label_path = root / f"y_{partition}.txt"
    missing_paths = [path for path in (text_path, label_path) if not path.is_file()]
    if missing_paths:
        missing_list = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing WiLI-2018 source file(s): {missing_list}")

    samples: list[WiliSample] = []
    text_count = 0
    label_count = 0
    mismatch_found = False
    sentinel = object()

    for index, (text, label) in enumerate(
        zip_longest(
            _iter_records(text_path),
            _iter_records(label_path),
            fillvalue=sentinel,
        ),
        start=1,
    ):
        if text is not sentinel:
            text_count += 1
        if label is not sentinel:
            label_count += 1
        if text is sentinel or label is sentinel:
            mismatch_found = True
            continue
        if not label or label.isspace() or label != label.strip():
            raise WiliDatasetError(
                f"Invalid language label at {partition} record {index}: {label!r}."
            )
        samples.append(
            WiliSample(
                sample_id=f"{partition}:{index:06d}",
                text=text,
                label=label,
            )
        )

    if mismatch_found:
        raise WiliDatasetError(
            f"Sample-label count mismatch in {partition}: "
            f"{text_count} texts and {label_count} labels."
        )

    return WiliPartition(name=partition, samples=tuple(samples))
