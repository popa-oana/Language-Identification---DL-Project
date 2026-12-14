"""Structural integration checks for the preserved EDA manifests."""

import json
from pathlib import Path

from language_identification.data.manifests import (
    ExperimentScope,
    load_experiment_manifests,
    validate_reference_cardinalities,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_preserved_manifests_match_documented_reference_scope() -> None:
    split_directory = REPOSITORY_ROOT / "data" / "splits"
    pilot_metadata_path = REPOSITORY_ROOT / "results" / "eda" / "tables" / "pilot_metadata.json"
    pilot_metadata = json.loads(pilot_metadata_path.read_text(encoding="utf-8"))
    expected_pilot_labels = frozenset(pilot_metadata["language_labels"])

    full = load_experiment_manifests(split_directory, ExperimentScope.FULL)
    pilot = load_experiment_manifests(split_directory, ExperimentScope.PILOT)
    validate_reference_cardinalities(full, pilot, expected_pilot_labels)
