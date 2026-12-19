"""Reproduce the Phase A epoch histories from the preserved training logs."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import re


FIELDS = (
    "experiment_id", "device", "epoch", "global_step", "training_loss",
    "validation_loss", "validation_accuracy", "validation_macro_f1",
    "best_epoch", "epochs_without_improvement", "epoch_seconds",
    "checkpoint_generation", "status",
)
LOG_FIELDS = (
    "epoch", "step", "train_loss", "val_loss", "val_accuracy",
    "val_macro_f1", "best_epoch", "no_improvement", "seconds",
    "checkpoint", "status",
)
EPOCH_LINE = re.compile(
    r"(?P<experiment_id>\S+) (?P<device>\S+) "
    + " ".join(rf"{key}=(?P<{key}>\S+)" for key in LOG_FIELDS)
)


def history_bytes(experiment: Path) -> bytes:
    """Parse every epoch in order, preserving the original numeric strings."""
    logs = sorted(experiment.glob("*.txt"))
    if len(logs) != 1:
        raise ValueError(f"Expected exactly one preserved log: {experiment}")
    summary = json.loads((experiment / "experiment_summary.json").read_bytes())
    rows = []
    for line in logs[0].read_text(encoding="utf-8").splitlines():
        if " epoch=" not in line:
            continue
        match = EPOCH_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"Malformed epoch log line: {line}")
        values = match.groupdict()
        if values["experiment_id"] != summary["experiment_id"]:
            raise ValueError(f"Unexpected experiment identifier: {line}")
        rows.append([values["experiment_id"], values["device"],
                     *(values[key] for key in LOG_FIELDS)])
    epochs = [int(row[2]) for row in rows]
    if epochs != list(range(1, summary["completed_epochs"] + 1)):
        raise ValueError(f"Incomplete or unordered epoch history: {experiment}")
    if rows[-1][3] != str(summary["global_step"]) or rows[-1][-1] != summary["status"]:
        raise ValueError(f"Final epoch disagrees with experiment summary: {experiment}")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Path to results/training (default: script location).")
    parser.add_argument("--write", action="store_true",
                        help="Regenerate histories instead of checking existing bytes.")
    args = parser.parse_args()
    experiments = sorted((args.root / "experiments").glob("*/*/experiment_summary.json"))
    if len(experiments) != 9:
        raise ValueError(f"Expected 9 experiments; found {len(experiments)}.")
    total = 0
    for summary in experiments:
        data = history_bytes(summary.parent)
        destination = summary.parent / "training_history.csv"
        if args.write:
            destination.write_bytes(data)
        elif destination.read_bytes() != data:
            raise ValueError(f"History differs from preserved log: {destination}")
        total += len(data.splitlines()) - 1
    if total != 122:
        raise ValueError(f"Expected 122 epoch records; found {total}.")
    print(f"{'Regenerated' if args.write else 'Verified'} {len(experiments)} histories, {total} epoch records.")


if __name__ == "__main__":
    main()
