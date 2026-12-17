"""Synthetic checkpoint, interruption, and epoch-boundary resume tests."""

import copy
import csv
import gc
import json
import os
import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, RandomSampler

from language_identification.data.dataloaders import LanguageIdentificationCollator
from language_identification.data.dataset import LanguageIdentificationDataset
from language_identification.data.wili import WiliSample
from language_identification.evaluation.metrics import compute_classification_metrics_from_confusion_matrix
from language_identification.models import CharacterTransformerClassifier, TransformerConfig
from language_identification.preprocessing import CharacterVocabulary, LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash
from language_identification.preprocessing.tokenizer import CharacterLevelTokenizer
from language_identification.training import (
    CheckpointManager, TrainingConfig, TrainingRunError, build_optimizer, capture_random_state,
    create_experiment_metadata, fit, load_checkpoint, restore_checkpoint, restore_random_state, save_checkpoint,
    resume_training, seed_everything, validate_checkpoint,
)
from language_identification.training import checkpoints, experiments, runner


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def preserve_global_state(monkeypatch):
    rng = capture_random_state(device="cpu")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    original = LanguageIdentificationDataset.__getitem__

    def observed(dataset, index):
        _orders[id(dataset)].append(index)
        # Exercise restoration of Python and NumPy streams without changing the dataset contract.
        random.random()
        np.random.randint(2)
        return original(dataset, index)

    monkeypatch.setattr(LanguageIdentificationDataset, "__getitem__", observed)
    try:
        yield
    finally:
        _orders.clear()
        restore_random_state(rng, device="cpu")
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn


_orders = {}


def samples():
    return tuple(WiliSample(f"train:{i:06d}", "a" + "b" * i + "a", ("eng", "ron")[(i - 1) % 2])
                 for i in range(1, 13))


def sample_order(loader):
    return _orders[id(loader.dataset)]


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    root.mkdir()
    paths = {
        "split_train_validation": "train_validation.csv", "split_test": "test.csv",
        "vocabulary": "vocabulary.json", "label_encoder": "labels.json",
        "preprocessing_config": "preprocessing.json", "dataset_train_text": "x_train.txt",
        "dataset_train_labels": "y_train.txt", "dataset_test_text": "x_test.txt",
        "dataset_test_labels": "y_test.txt",
    }
    for role in ("split_train_validation", "split_test", "dataset_train_text", "dataset_train_labels",
                 "dataset_test_text", "dataset_test_labels"):
        (root / paths[role]).write_text(f"synthetic {role}\n", encoding="utf-8")
    (root / "x_train.txt").write_text("".join(s.text + "\n" for s in samples()), encoding="utf-8")
    (root / "y_train.txt").write_text("".join(s.label + "\n" for s in samples()), encoding="utf-8")
    with (root / "train_validation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("sample_id", "label", "normalized_hash", "partition"))
        for i, sample in enumerate(samples()):
            writer.writerow((sample.sample_id, sample.label, compute_normalized_hash(sample.text),
                             "train" if i < 8 else "validation"))
    vocabulary = CharacterVocabulary.from_texts(["ab", "ba"])
    vocabulary.save(root / paths["vocabulary"])
    LanguageLabelEncoder.from_labels(["eng", "ron"]).save(root / paths["label_encoder"])
    preprocessing = {
        "schema_version": 1, "scope": "pilot", "attention_mask": {"padding": False, "valid_token": True},
        "normalization": {"preserve_case": True, "unicode_form": "NFC", "whitespace": "collapse_and_strip"},
        "batch_size": 2, "max_length": 8, "min_frequency": 1, "num_classes": 2, "num_workers": 0,
        "pad_id": 0, "padding": "dynamic_right", "pin_memory": False, "pipeline_commit": "a" * 40,
        "seed": 42, "tokenization": "unicode_code_point", "truncation": "prefix", "unk_id": 1,
        "vocabulary_size": len(vocabulary),
    }
    (root / paths["preprocessing_config"]).write_text(json.dumps(preprocessing), encoding="utf-8")
    monkeypatch.setattr(experiments, "collect_git_provenance", lambda root: experiments.GitProvenance(None, None))
    seed_everything(42)
    metadata = create_experiment_metadata(
        scope="pilot", profile="compact", run_id=1,
        model_config=TransformerConfig(len(vocabulary), 2, 0, 8, 8, 2, 1, 16, 0.25),
        training_config=TrainingConfig(batch_size=2, max_epochs=5, device="cpu"),
        artifact_root=root, artifact_paths=paths, resolved_device="cpu", git_root=root,
    )
    return metadata, root


def loaders(seed=42):
    vocabulary = CharacterVocabulary.from_texts(["ab", "ba"])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    encoder = LanguageLabelEncoder.from_labels(["eng", "ron"])
    train_data, val_data = (LanguageIdentificationDataset(part, tokenizer, encoder)
                            for part in (samples()[:8], samples()[8:]))
    _orders[id(train_data)], _orders[id(val_data)] = [], []
    generators = {name: torch.Generator().manual_seed(seed + offset)
                  for offset, name in enumerate(("training", "validation"))}
    collator = LanguageIdentificationCollator(4, 2, 8)
    training = DataLoader(train_data, batch_size=2, shuffle=True, generator=generators["training"],
                          collate_fn=collator, num_workers=0)
    validation = DataLoader(val_data, batch_size=2, shuffle=False, generator=generators["validation"],
                            collate_fn=collator, num_workers=0)
    return training, validation, generators


def start(protocol, directory, until_epoch=None):
    metadata, root = protocol
    seed_everything(metadata.training_config.seed)
    training, validation, generators = loaders()
    model = CharacterTransformerClassifier(metadata.model_config)
    optimizer = build_optimizer(model, metadata.training_config.optimizer)
    manager = CheckpointManager(directory)
    result = fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root,
                 manager=manager, generators=generators, device="cpu", until_epoch=until_epoch)
    return result, model, optimizer, training, validation, generators, manager


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_nested_equal(a, b)
    else:
        assert left == right


def max_tensor_difference(left, right):
    if isinstance(left, torch.Tensor):
        return float((left.cpu().to(torch.float64) - right.cpu().to(torch.float64)).abs().max()) if left.numel() else 0.0
    if isinstance(left, dict):
        return max((max_tensor_difference(left[k], right[k]) for k in left), default=0.0)
    if isinstance(left, (tuple, list)):
        return max((max_tensor_difference(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    return 0.0


def numerical_history(state):
    return tuple(replace(r, training=replace(r.training, duration_seconds=0),
                         validation=replace(r.validation, duration_seconds=0)) for r in state.history.records)


def test_interrupted_matches_uninterrupted(protocol, tmp_path):
    metadata, root = protocol
    metadata = replace(metadata, training_config=replace(metadata.training_config, early_stopping_patience=5))
    protocol = metadata, root
    full, model_a, opt_a, train_a, _, gen_a, _ = start(protocol, tmp_path / "full")
    rng_a = capture_random_state(device="cpu", generators=gen_a)
    partial, model_b, opt_b, train_b, val_b, gen_b, manager = start(protocol, tmp_path / "resumed", until_epoch=2)
    assert partial.status == "running" and partial.completed_epochs == 2
    first_order = list(sample_order(train_b))
    # Drop every original training object. Rebuild loaders with intentionally different seeds.
    del model_b, opt_b, train_b, val_b, gen_b
    gc.collect()
    random.seed(999)
    np.random.seed(999)
    torch.random.default_generator.manual_seed(999)
    training, validation, generators = loaders(seed=999)
    resumed, model_b, opt_b = resume_training(training, validation, metadata=metadata, artifact_root=root,
                                               manager=manager, generators=generators, device="cpu")
    rng_b = capture_random_state(device="cpu", generators=generators)
    assert sample_order(train_a) == first_order + sample_order(training)
    assert full.completed_epochs == resumed.completed_epochs == metadata.training_config.max_epochs
    assert full.status == resumed.status == "max_epochs" and full.global_step == resumed.global_step
    assert full.best_epoch == resumed.best_epoch and full.best_validation_macro_f1 == resumed.best_validation_macro_f1
    assert full.state.early_stopping == resumed.state.early_stopping
    assert numerical_history(full.state) == numerical_history(resumed.state)
    assert_nested_equal(model_a.state_dict(), model_b.state_dict())
    assert_nested_equal(dict(model_a.named_buffers()), dict(model_b.named_buffers()))
    assert_nested_equal(opt_a.state_dict(), opt_b.state_dict())
    assert_nested_equal(rng_a, rng_b)
    print("Exact CPU resume differences:",
          {"epochs": resumed.completed_epochs, "global_step": resumed.global_step,
           "best_epoch": resumed.best_epoch, "model": max_tensor_difference(model_a.state_dict(), model_b.state_dict()),
           "buffers": max_tensor_difference(dict(model_a.named_buffers()), dict(model_b.named_buffers())),
           "optimizer": max_tensor_difference(opt_a.state_dict(), opt_b.state_dict()),
           "loss": max(abs(getattr(a, split).loss - getattr(b, split).loss)
                       for a, b in zip(full.state.history.records, resumed.state.history.records, strict=True)
                       for split in ("training", "validation")),
           "metrics": max(abs(getattr(getattr(a, split), metric) - getattr(getattr(b, split), metric))
                          for a, b in zip(full.state.history.records, resumed.state.history.records, strict=True)
                          for split in ("training", "validation")
                          for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"))})


def test_patience_and_best_survive_resume(protocol, tmp_path, monkeypatch):
    original = runner.validate_one_epoch

    def fixed_validation(*args, **kwargs):
        result = original(*args, **kwargs)
        # Controlled plateau with the same support as the synthetic validation set.
        metrics = compute_classification_metrics_from_confusion_matrix(((2, 0), (0, 2)))
        return replace(result, metrics=metrics)

    monkeypatch.setattr(runner, "validate_one_epoch", fixed_validation)
    full, *_ = start(protocol, tmp_path / "full")
    partial, _, _, _, _, _, manager = start(protocol, tmp_path / "partial", until_epoch=2)
    assert partial.state.early_stopping.epochs_without_improvement == 1
    training, validation, generators = loaders(999)
    metadata, root = protocol
    resumed, _, _ = resume_training(training, validation, metadata=metadata, artifact_root=root, manager=manager,
                                     generators=generators, device="cpu")
    assert full.completed_epochs == resumed.completed_epochs == 4
    assert full.status == resumed.status == "early_stopping"
    assert resumed.best_epoch == 1 and resumed.best.epoch == 1 and resumed.latest.epoch == 4
    assert numerical_history(full.state) == numerical_history(resumed.state)
    assert load_checkpoint(manager, expected_metadata=metadata, artifact_root=root, role="best").state.completed_epochs == 1
    before = len(sample_order(training))
    again, _, _ = resume_training(training, validation, metadata=metadata, artifact_root=root, manager=manager,
                                   generators=generators, device="cpu")
    assert again.state == resumed.state and len(sample_order(training)) == before


def test_round_trip_weights_only_and_optimizer_moments(protocol, tmp_path):
    metadata, root = protocol
    result, model, optimizer, _, _, generators, manager = start(protocol, tmp_path / "run", until_epoch=1)
    path = manager.root / result.latest.artifact.path
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["optimizer_state"]["state"]
    assert all(v["step"].item() == result.global_step for v in raw["optimizer_state"]["state"].values())
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root, device="cpu")
    training, validation, new_generators = loaders(999)
    restored = restore_checkpoint(loaded, expected_metadata=metadata, artifact_root=root,
                                  generators=new_generators, device="cpu")
    assert restored.model is not model and restored.optimizer is not optimizer
    assert restored.state == result.state
    assert_nested_equal(restored.model.state_dict(), model.state_dict())
    assert_nested_equal(dict(restored.model.named_buffers()), dict(model.named_buffers()))
    assert_nested_equal(restored.optimizer.state_dict(), optimizer.state_dict())
    assert_nested_equal(capture_random_state(device="cpu", generators=new_generators), raw["random_state"])


@pytest.mark.parametrize("change", ["schema", "model_shape", "model_dtype", "model_nan", "optimizer_inf", "optimizer_shape",
                                    "optimizer_step", "optimizer_group", "optimizer_names", "rng", "history"])
def test_reject_invalid_payload(protocol, tmp_path, change):
    metadata, root = protocol
    result, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    manager = rest[-1]
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root)
    payload = copy.deepcopy(loaded.payload)
    model_key = next(iter(payload["model_state"]))
    opt_key = next(iter(payload["optimizer_state"]["state"]))
    opt = payload["optimizer_state"]["state"][opt_key]
    if change == "schema":
        payload["schema_version"] = 99
    elif change == "model_shape":
        payload["model_state"][model_key] = torch.zeros(1)
    elif change == "model_dtype":
        payload["model_state"][model_key] = payload["model_state"][model_key].double()
    elif change == "model_nan":
        payload["model_state"][model_key].view(-1)[0] = float("nan")
    elif change == "optimizer_inf":
        opt["exp_avg"].view(-1)[0] = float("inf")
    elif change == "optimizer_shape":
        opt["exp_avg_sq"] = torch.zeros(1)
    elif change == "optimizer_step":
        opt["step"] += 1
    elif change == "optimizer_group":
        payload["optimizer_state"]["param_groups"][0]["lr"] *= 2
    elif change == "optimizer_names":
        payload["optimizer_parameter_names"][0].reverse()
    elif change == "rng":
        payload["random_state"]["torch_cpu"] = torch.zeros(2, dtype=torch.uint8)
    else:
        state = json.loads(payload["state_json"])
        state["records"][0]["global_step"] += 1
        payload["state_json"] = json.dumps(state)
    with pytest.raises((ValueError, TypeError)):
        validate_checkpoint(payload, expected_metadata=metadata, artifact_root=root, device="cpu")


@pytest.mark.parametrize("change", ["model", "training", "optimizer", "profile", "scope", "run", "artifact", "device"])
def test_reject_incompatible_metadata(protocol, tmp_path, change):
    metadata, root = protocol
    _, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(rest[-1], expected_metadata=metadata, artifact_root=root)
    if change == "model":
        other = replace(metadata, model_config=replace(metadata.model_config, dropout=0.5))
    elif change == "training":
        other = replace(metadata, training_config=replace(metadata.training_config, max_epochs=6))
    elif change == "optimizer":
        opt = replace(metadata.training_config.optimizer, learning_rate=0.01)
        other = replace(metadata, training_config=replace(metadata.training_config, optimizer=opt))
    elif change == "profile":
        other = replace(metadata, profile="different")
    elif change == "scope":
        # The metadata validator also requires the preprocessing scope to agree.
        raw = json.loads(metadata.preprocessing_json)
        raw["scope"] = "full"
        other = replace(metadata, scope="full", preprocessing_json=json.dumps(raw))
    elif change == "run":
        other = replace(metadata, run_id=2)
    elif change == "artifact":
        (root / "x_train.txt").write_text("changed", encoding="utf-8")
        other = metadata
    else:
        with pytest.raises((ValueError, RuntimeError), match="device|CUDA"):
            validate_checkpoint(loaded.payload, expected_metadata=metadata, artifact_root=root, device="cuda")
        return
    with pytest.raises(ValueError):
        validate_checkpoint(loaded.payload, expected_metadata=other, artifact_root=root, device="cpu")


@pytest.mark.parametrize("damage", ["truncated", "checksum", "missing", "manifest", "path", "incomplete"])
def test_corrupt_latest_requires_explicit_recovery(protocol, tmp_path, damage):
    metadata, root = protocol
    result, *rest = start(protocol, tmp_path / "run", until_epoch=2)
    manager = rest[-1]
    latest = manager.root / result.latest.artifact.path
    manifest_path = manager.root / "checkpoint_manifest.json"
    if damage == "truncated":
        latest.write_bytes(b"partial")
    elif damage == "checksum":
        data = bytearray(latest.read_bytes())
        data[len(data) // 2] ^= 1
        latest.write_bytes(data)
    elif damage == "missing":
        latest.unlink()
    elif damage == "manifest":
        manifest_path.write_text("{", encoding="utf-8")
    else:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if damage == "path":
            raw["latest"]["artifact"]["path"] = "../outside.pt"
        else:
            del raw["latest"]["artifact"]["sha256"]
        manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    options = dict(expected_metadata=metadata, artifact_root=root)
    with pytest.raises(ValueError, match="invalid"):
        load_checkpoint(manager, **options)
    recovered = load_checkpoint(manager, allow_recovery=True, **options)
    assert recovered.state.completed_epochs == 1 and recovered.recovery_reason
    training, validation, generators = loaders(999)
    with pytest.raises(ValueError, match="Promote"):
        restore_checkpoint(recovered, generators=generators, device="cpu", **options)
    assert manager.recover(**options)
    resumed, _, _ = resume_training(training, validation, metadata=metadata, artifact_root=root,
                                     manager=manager, generators=generators, device="cpu", until_epoch=2)
    assert resumed.completed_epochs == 2
    assert load_checkpoint(manager, **options).state.completed_epochs == 2


def test_no_valid_generation_and_orphans_are_not_published(protocol, tmp_path):
    metadata, root = protocol
    result, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    manager = rest[-1]
    (manager.root / ".pending-orphan").write_bytes(b"ignored")
    (manager.root / "generations" / "orphan.pt").write_bytes(b"ignored")
    assert load_checkpoint(manager, expected_metadata=metadata, artifact_root=root).state.completed_epochs == 1
    (manager.root / result.latest.artifact.path).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="No valid checkpoint"):
        load_checkpoint(manager, expected_metadata=metadata, artifact_root=root, allow_recovery=True)


def test_repeated_recovery_preserves_lineage_and_can_publish(protocol, tmp_path, monkeypatch):
    metadata, root = protocol
    original = runner.validate_one_epoch

    def plateau(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, metrics=compute_classification_metrics_from_confusion_matrix(((2, 0), (0, 2))))

    monkeypatch.setattr(runner, "validate_one_epoch", plateau)
    result, *rest = start(protocol, tmp_path / "run", until_epoch=3)
    manager = rest[-1]
    options = dict(expected_metadata=metadata, artifact_root=root, device="cpu")
    manifest = manager._read_manifest()
    assert manifest.latest.epoch == 3 and manifest.previous.epoch == 2 and manifest.best.epoch == 1
    second = manifest.previous
    (manager.root / manifest.latest.artifact.path).write_bytes(b"corrupt epoch three")
    (manager.root / "checkpoint_manifest.previous.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Active checkpoint"):
        load_checkpoint(manager, **options)
    assert manager.recover(**options)
    promoted = manager._read_manifest()
    assert promoted.latest == second and promoted.previous.epoch == 1 and promoted.best.epoch == 1
    assert manager._read_manifest("checkpoint_manifest.previous.json").latest == promoted.previous
    (manager.root / second.artifact.path).write_bytes(b"corrupt epoch two")
    assert manager.recover(**options)
    first = manager._read_manifest()
    assert first.latest.epoch == first.best.epoch == 1 and first.previous is None
    assert manager.recover(**options) is None
    training, validation, generators = loaders(999)
    resumed, _, _ = resume_training(training, validation, metadata=metadata, artifact_root=root,
                                    manager=manager, generators=generators, device="cpu", until_epoch=2)
    assert resumed.completed_epochs == 2 and resumed.latest.generation != second.generation
    assert resumed.best == first.best


def publish_with_second_best(protocol, directory, monkeypatch, until_epoch=3):
    original = runner.validate_one_epoch
    calls = 0

    def controlled_validation(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        matrix = ((1, 1), (1, 1)) if calls == 1 else ((2, 0), (0, 2))
        return replace(result, metrics=compute_classification_metrics_from_confusion_matrix(matrix))

    monkeypatch.setattr(runner, "validate_one_epoch", controlled_validation)
    result, *rest = start(protocol, directory, until_epoch=until_epoch)
    assert result.best_epoch == 2
    return rest[-1]


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_recovery_keeps_valid_best_without_invalid_predecessor(protocol, tmp_path, monkeypatch, damage):
    metadata, root = protocol
    manager = publish_with_second_best(protocol, tmp_path / "run", monkeypatch)
    active = manager._read_manifest()
    second = manager._snapshot_for(active.previous, active.previous_best)
    assert active.latest.epoch == 3 and active.best == second.latest == second.best
    assert second.previous.epoch == 1
    first_path = manager.root / second.previous.artifact.path
    if damage == "corrupt":
        first_path.write_bytes(b"corrupt epoch one")
    else:
        first_path.unlink()
    (manager.root / active.latest.artifact.path).write_bytes(b"corrupt epoch three")
    options = dict(expected_metadata=metadata, artifact_root=root, device="cpu")
    manager._verify_manifest(checkpoints.CheckpointManifest(second.latest, second.best), **options)
    with pytest.raises(ValueError, match="Active checkpoint"):
        load_checkpoint(manager, **options)
    assert manager.recover(**options)
    promoted = manager._read_manifest()
    assert promoted.latest == promoted.best == second.latest
    assert promoted.previous is promoted.previous_best is None
    assert manager._read_manifest("checkpoint_manifest.previous.json") == promoted
    assert load_checkpoint(manager, **options).state.completed_epochs == 2
    training, validation, generators = loaders(999)
    resumed, _, _ = resume_training(training, validation, metadata=metadata, artifact_root=root,
                                    manager=manager, generators=generators, device="cpu", until_epoch=3)
    assert resumed.completed_epochs == 3 and resumed.latest.generation != active.latest.generation
    assert resumed.best == second.best
    assert manager._read_manifest().previous == second.latest


def test_recovery_rejects_valid_but_inconsistent_predecessor_history(protocol, tmp_path, monkeypatch):
    metadata, root = protocol
    manager = publish_with_second_best(protocol, tmp_path / "run", monkeypatch)
    active = manager._read_manifest()
    second = manager._snapshot_for(active.previous, active.previous_best)
    first_path = manager.root / second.previous.artifact.path
    payload = torch.load(first_path, map_location="cpu", weights_only=True)
    state = json.loads(payload["state_json"])
    state["records"][0]["training"]["loss"] += 0.125
    payload["state_json"] = json.dumps(state)
    torch.save(payload, first_path)
    first = replace(second.previous, artifact=checkpoints.fingerprint_file(manager.root, second.previous.artifact.path))
    changed = replace(second, previous=first, previous_best=first)
    snapshot = manager.root / f"generations/{second.latest.generation}.manifest.json"
    snapshot.write_text(changed.to_json(), encoding="utf-8")
    (manager.root / "checkpoint_manifest.previous.json").write_text(changed.to_json(), encoding="utf-8")
    (manager.root / active.latest.artifact.path).write_bytes(b"corrupt epoch three")
    options = dict(expected_metadata=metadata, artifact_root=root, device="cpu")
    manager._verify_manifest(changed, **options)
    manager._verify_manifest(checkpoints.CheckpointManifest(first, first), **options)
    selected, reason = manager._select(allow_recovery=True, **options)
    assert reason and selected.latest == first
    assert manager.recover(**options)
    assert load_checkpoint(manager, **options).state.completed_epochs == 1


def test_recovery_rejects_corrupted_required_best(protocol, tmp_path, monkeypatch):
    metadata, root = protocol
    manager = publish_with_second_best(protocol, tmp_path / "run", monkeypatch)
    active = manager._read_manifest()
    assert active.latest.epoch == 3 and active.best.epoch == 2
    (manager.root / active.best.artifact.path).write_bytes(b"corrupt required best")
    options = dict(expected_metadata=metadata, artifact_root=root, device="cpu")
    with pytest.raises(ValueError, match="Active checkpoint"):
        load_checkpoint(manager, **options)
    assert manager.recover(**options)
    assert load_checkpoint(manager, **options).state.completed_epochs == 1


def test_recovery_discards_invalid_predecessor_best_reference(protocol, tmp_path, monkeypatch):
    metadata, root = protocol
    manager = publish_with_second_best(protocol, tmp_path / "run", monkeypatch)
    active = manager._read_manifest()
    second = manager._snapshot_for(active.previous, active.previous_best)
    invalid = replace(second.previous, artifact=replace(second.previous.artifact, sha256="0" * 64))
    changed = replace(second, previous_best=invalid)
    (manager.root / f"generations/{second.latest.generation}.manifest.json").write_text(
        changed.to_json(), encoding="utf-8")
    (manager.root / active.latest.artifact.path).write_bytes(b"corrupt epoch three")
    assert manager.recover(expected_metadata=metadata, artifact_root=root, device="cpu")
    promoted = manager._read_manifest()
    assert promoted.latest == promoted.best == second.latest
    assert promoted.previous is promoted.previous_best is None


@pytest.mark.parametrize("inconsistent", [False, True])
def test_recovery_checks_valid_predecessor_history_even_if_its_best_is_corrupt(
    protocol, tmp_path, monkeypatch, inconsistent,
):
    metadata, root = protocol
    original = runner.validate_one_epoch
    calls = 0

    def controlled_validation(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        matrix = ((1, 1), (1, 1)) if calls < 3 else ((2, 0), (0, 2))
        return replace(result, metrics=compute_classification_metrics_from_confusion_matrix(matrix))

    monkeypatch.setattr(runner, "validate_one_epoch", controlled_validation)
    _, *rest = start(protocol, tmp_path / "run", until_epoch=4)
    manager = rest[-1]
    active = manager._read_manifest()
    third = manager._snapshot_for(active.previous, active.previous_best)
    second = manager._snapshot_for(third.previous, third.previous_best)
    assert third.best.epoch == 3 and second.best.epoch == 1
    if inconsistent:
        path = manager.root / second.latest.artifact.path
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = json.loads(payload["state_json"])
        state["records"][0]["training"]["loss"] += 0.125
        payload["state_json"] = json.dumps(state)
        torch.save(payload, path)
        changed = replace(second.latest, artifact=checkpoints.fingerprint_file(manager.root, second.latest.artifact.path))
        third = replace(third, previous=changed)
        (manager.root / f"generations/{third.latest.generation}.manifest.json").write_text(
            third.to_json(), encoding="utf-8")
    (manager.root / second.best.artifact.path).write_bytes(b"corrupt older best")
    (manager.root / active.latest.artifact.path).write_bytes(b"corrupt epoch four")
    options = dict(expected_metadata=metadata, artifact_root=root, device="cpu")
    manager._verify_manifest(third, **options)
    manager._read_generation(third.previous, **options)
    if inconsistent:
        with pytest.raises(ValueError, match="No valid checkpoint"):
            manager.recover(**options)
    else:
        assert manager.recover(**options)
        promoted = manager._read_manifest()
        assert promoted.latest == third.latest and promoted.previous is None


@pytest.mark.parametrize("damage", ["checkpoint", "manifest"])
def test_repeated_recovery_can_follow_published_lineage_past_a_gap(protocol, tmp_path, monkeypatch, damage):
    metadata, root = protocol
    manager = publish_with_second_best(protocol, tmp_path / "run", monkeypatch, until_epoch=5)
    active = manager._read_manifest()
    fourth = manager._snapshot_for(active.previous, active.previous_best)
    assert fourth.latest.epoch == 4 and fourth.previous.epoch == 3
    (manager.root / active.latest.artifact.path).write_bytes(b"corrupt epoch five")
    (manager.root / fourth.previous.artifact.path).write_bytes(b"corrupt epoch three")
    options = dict(expected_metadata=metadata, artifact_root=root, device="cpu")
    assert manager.recover(**options)
    promoted = manager._read_manifest()
    assert promoted.latest == fourth.latest and promoted.previous is None
    (manager.root / promoted.latest.artifact.path).write_bytes(b"corrupt epoch four")
    if damage == "manifest":
        (manager.root / "checkpoint_manifest.json").write_text("{", encoding="utf-8")
    assert manager.recover(**options)
    assert load_checkpoint(manager, **options).state.completed_epochs == 2


@pytest.mark.parametrize("damage", ["missing_predecessor", "corrupt_best", "unpublished_only"])
def test_recovery_rejects_unverifiable_generations(protocol, tmp_path, monkeypatch, damage):
    metadata, root = protocol
    original = runner.validate_one_epoch

    def plateau(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, metrics=compute_classification_metrics_from_confusion_matrix(((2, 0), (0, 2))))

    monkeypatch.setattr(runner, "validate_one_epoch", plateau)
    _, *rest = start(protocol, tmp_path / "run", until_epoch=3)
    manager = rest[-1]
    manifest = manager._read_manifest()
    if damage == "missing_predecessor":
        (manager.root / manifest.latest.artifact.path).write_bytes(b"bad")
        (manager.root / manifest.previous.artifact.path).unlink()
        # Epoch one remains reachable through the verified previous manifest.
        assert manager.recover(expected_metadata=metadata, artifact_root=root)
        assert manager._read_manifest().latest.epoch == 1
        return
    if damage == "corrupt_best":
        (manager.root / manifest.best.artifact.path).write_bytes(b"bad best")
    else:
        (manager.root / "checkpoint_manifest.json").write_text("{", encoding="utf-8")
        (manager.root / "checkpoint_manifest.previous.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid checkpoint"):
        manager.recover(expected_metadata=metadata, artifact_root=root)


@pytest.mark.parametrize("change", [
    "short", "order", "id", "label", "text", "validation", "vocabulary", "mapping", "tokenizer",
    "shuffle", "sampler_generator", "collator_type", "collator_length", "batch", "drop_last",
    "workers", "pin",
])
def test_loader_contract_rejects_changes_before_restoration_or_updates(protocol, tmp_path, monkeypatch, change):
    metadata, root = protocol
    training, validation, generators = loaders()
    dataset = training.dataset
    source = list(dataset.samples)
    tokenizer, encoder = dataset.tokenizer, dataset.label_encoder
    options = dict(batch_size=2, shuffle=True, generator=generators["training"], collate_fn=training.collate_fn)
    if change == "short":
        source.pop()
    elif change == "order":
        source.reverse()
    elif change in ("id", "label", "text"):
        field, value = {"id": ("sample_id", "train:999999"), "label": ("label", "ron"),
                        "text": ("text", "changed")}[change]
        source[0] = replace(source[0], **{field: value})
    elif change == "validation":
        source = list(validation.dataset.samples)
    elif change == "vocabulary":
        tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["abc"]))
    elif change == "mapping":
        encoder = LanguageLabelEncoder.from_labels(["deu", "ron"])
    elif change == "tokenizer":
        class CustomTokenizer(CharacterLevelTokenizer):
            pass
        tokenizer = CustomTokenizer(tokenizer.vocabulary)
    elif change == "shuffle":
        options["shuffle"] = False
    elif change == "sampler_generator":
        options["shuffle"] = False
        options["sampler"] = RandomSampler(dataset, generator=torch.Generator().manual_seed(7))
    elif change == "collator_type":
        options["collate_fn"] = lambda batch: batch
    elif change == "collator_length":
        options["collate_fn"] = LanguageIdentificationCollator(4, 2, 7)
    elif change == "batch":
        options["batch_size"] = 3
    elif change == "drop_last":
        options["drop_last"] = True
    elif change == "workers":
        options["num_workers"] = 1
    elif change == "pin":
        options["pin_memory"] = True
    changed = LanguageIdentificationDataset(source, tokenizer, encoder)
    # Bind the sampler to the replacement dataset, while retaining the wrong generator.
    if change == "sampler_generator":
        options["sampler"] = RandomSampler(changed, generator=torch.Generator().manual_seed(7))
    bad = DataLoader(changed, **options)
    model = CharacterTransformerClassifier(metadata.model_config)
    optimizer = build_optimizer(model, metadata.training_config.optimizer)
    before = copy.deepcopy(model.state_dict())

    def forbidden(*args, **kwargs):
        pytest.fail("An incompatible loader must be rejected before restoration or training.")

    monkeypatch.setattr(runner, "restore_checkpoint", forbidden)
    monkeypatch.setattr(runner, "train_one_epoch", forbidden)
    with pytest.raises(ValueError):
        resume_training(bad, validation, metadata=metadata, artifact_root=root,
                        manager=CheckpointManager(tmp_path / "run"), generators=generators, device="cpu")
    with pytest.raises(ValueError):
        fit(model, bad, validation, optimizer, metadata=metadata, artifact_root=root,
            manager=CheckpointManager(tmp_path / "run"), generators=generators, device="cpu")
    assert_nested_equal(before, model.state_dict())


@pytest.mark.parametrize("failure", ["write", "generation", "snapshot", "backup", "manifest"])
def test_interrupted_publication_preserves_previous(protocol, tmp_path, monkeypatch, failure):
    metadata, root = protocol
    result, model, optimizer, training, validation, generators, manager = start(
        protocol, tmp_path / "run", until_epoch=1)
    original_manifest = (manager.root / "checkpoint_manifest.json").read_bytes()
    if failure == "write":
        def broken_save(payload, stream):
            stream.write(b"partial")
            raise OSError("injected write failure")
        monkeypatch.setattr(checkpoints.torch, "save", broken_save)
    else:
        original_replace = checkpoints.os.replace

        def broken_replace(source, target):
            name = checkpoints.Path(target).name
            matches = ((failure == "generation" and name.endswith(".pt"))
                       or (failure == "snapshot" and name.endswith(".manifest.json"))
                       or (failure == "backup" and name == "checkpoint_manifest.previous.json")
                       or (failure == "manifest" and name == "checkpoint_manifest.json"))
            if matches:
                raise OSError(f"injected {failure} failure")
            return original_replace(source, target)

        monkeypatch.setattr(checkpoints.os, "replace", broken_replace)
    with pytest.raises(TrainingRunError) as error:
        fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root, manager=manager,
            generators=generators, device="cpu", state=result.state, until_epoch=2)
    assert error.value.operation == "checkpoint publication" and error.value.last_published_epoch == 1
    assert (manager.root / "checkpoint_manifest.json").read_bytes() == original_manifest
    assert load_checkpoint(manager, expected_metadata=metadata, artifact_root=root).state.completed_epochs == 1
    assert not list(manager.root.rglob(".pending-*"))


@pytest.mark.parametrize(("function", "operation"), [("train_one_epoch", "training"),
                                                     ("validate_one_epoch", "validation")])
def test_engine_failure_does_not_publish_partial_epoch(protocol, tmp_path, monkeypatch, function, operation):
    metadata, root = protocol
    result, model, optimizer, training, validation, generators, manager = start(
        protocol, tmp_path / "run", until_epoch=1)

    def fail(*args, **kwargs):
        raise RuntimeError("injected engine failure")

    monkeypatch.setattr(runner, function, fail)
    with pytest.raises(TrainingRunError) as error:
        fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root, manager=manager,
            generators=generators, device="cpu", state=result.state, until_epoch=2)
    assert (error.value.operation, error.value.last_published_epoch) == (operation, 1)
    assert load_checkpoint(manager, expected_metadata=metadata, artifact_root=root).state.completed_epochs == 1


@pytest.mark.parametrize("target", ["model", "optimizer", "buffer"])
def test_nonfinite_live_state_cannot_be_published(protocol, tmp_path, target):
    metadata, root = protocol
    result, model, optimizer, _, _, generators, manager = start(protocol, tmp_path / "run", until_epoch=1)
    if target == "model":
        with torch.no_grad():
            next(model.parameters()).view(-1)[0] = float("nan")
    elif target == "optimizer":
        next(iter(optimizer.state.values()))["exp_avg_sq"].view(-1)[0] = float("inf")
    else:
        next(model.buffers()).view(-1)[0] += 1
    with pytest.raises(ValueError, match="non-finite|buffers"):
        save_checkpoint(manager, model=model, optimizer=optimizer, state=result.state, metadata=metadata,
                        artifact_root=root, generators=generators)
    assert load_checkpoint(manager, expected_metadata=metadata, artifact_root=root).state.completed_epochs == 1


def test_best_is_not_a_resume_source_even_if_it_is_latest(protocol, tmp_path):
    metadata, root = protocol
    _, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(rest[-1], expected_metadata=metadata, artifact_root=root, role="best")
    _, _, generators = loaders()
    with pytest.raises(ValueError, match="latest"):
        restore_checkpoint(loaded, expected_metadata=metadata, artifact_root=root, generators=generators, device="cpu")


def historical_protocol(protocol, *, seed=42, batch_size=32, historical_workers=0, historical_pin=False):
    """Create a synthetic historical artifact and an independently configured experiment."""
    metadata, root = protocol
    artifacts = dict(metadata.artifacts)
    historical = metadata.preprocessing_config
    historical.update(batch_size=32, num_workers=historical_workers, pin_memory=historical_pin, seed=42)
    (root / artifacts["preprocessing_config"].path).write_text(json.dumps(historical), encoding="utf-8")
    config = replace(metadata.training_config, seed=seed, batch_size=batch_size, max_epochs=3)
    updated = create_experiment_metadata(
        scope=metadata.scope, profile=metadata.profile, run_id=metadata.run_id,
        model_config=metadata.model_config, training_config=config, artifact_root=root,
        artifact_paths={role: item.path for role, item in artifacts.items()},
        resolved_device="cpu", git_root=root,
    )
    return updated, root


def configured_loaders(config, seed=None):
    training, validation, generators = loaders(config.seed if seed is None else seed)
    return (
        DataLoader(training.dataset, batch_size=config.batch_size, shuffle=True,
                   collate_fn=training.collate_fn, generator=generators["training"],
                   num_workers=config.num_workers, pin_memory=config.pin_memory),
        DataLoader(validation.dataset, batch_size=config.batch_size, shuffle=False,
                   collate_fn=validation.collate_fn, generator=generators["validation"],
                   num_workers=config.num_workers, pin_memory=config.pin_memory),
        generators,
    )


@pytest.mark.parametrize(("seed", "batch_size", "historical_workers", "historical_pin"), [
    (123, 32, 0, False), (2026, 32, 0, False), (42, 64, 0, False), (42, 32, 2, True),
])
def test_historical_loader_settings_do_not_restrict_effective_checkpoint(
    protocol, tmp_path, seed, batch_size, historical_workers, historical_pin,
):
    metadata, root = historical_protocol(protocol, seed=seed, batch_size=batch_size,
                                         historical_workers=historical_workers, historical_pin=historical_pin)
    config = metadata.training_config
    seed_everything(config.seed)
    training, validation, generators = configured_loaders(config)
    model = CharacterTransformerClassifier(metadata.model_config)
    optimizer = build_optimizer(model, config.optimizer)
    manager = CheckpointManager(tmp_path / "run")
    result = fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root,
                 manager=manager, generators=generators, device="cpu", until_epoch=1)
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root, device="cpu")
    assert loaded.state == result.state
    assert loaded.metadata.training_config == config
    assert loaded.metadata.preprocessing_config["seed"] == 42
    assert loaded.metadata.preprocessing_config["batch_size"] == 32
    for changed in (replace(config, seed=(seed + 1)), replace(config, batch_size=batch_size + 1),
                    replace(config, num_workers=1), replace(config, pin_memory=True)):
        incompatible = replace(metadata, training_config=changed)
        with pytest.raises(ValueError, match="metadata mismatch"):
            load_checkpoint(manager, expected_metadata=incompatible, artifact_root=root)


@pytest.mark.parametrize(("field", "value"), [
    ("scope", "full"), ("max_length", 9), ("pad_id", 1), ("unk_id", 0),
    ("tokenization", "word"), ("normalization", {"preserve_case": True, "unicode_form": "NFD",
                                                 "whitespace": "collapse_and_strip"}),
])
def test_historical_loader_change_preserves_semantic_validation(protocol, field, value):
    metadata, root = historical_protocol(protocol, seed=123, batch_size=64)
    historical = metadata.preprocessing_config
    historical[field] = value
    with pytest.raises((ValueError, TypeError)):
        replace(metadata, preprocessing_json=json.dumps(historical))


@pytest.mark.parametrize("include_raw_test_fingerprints", [True, False])
def test_historical_loader_settings_preserve_exact_resume(protocol, tmp_path, include_raw_test_fingerprints):
    metadata, root = historical_protocol(protocol, seed=123, batch_size=64)
    if not include_raw_test_fingerprints:
        for role, item in metadata.artifacts:
            if role.startswith("dataset_test_"):
                (root / item.path).unlink()
        metadata = replace(metadata, artifacts=tuple(
            (role, item) for role, item in metadata.artifacts if not role.startswith("dataset_test_")
        ))
    config = metadata.training_config

    def run(directory, until_epoch=None):
        seed_everything(config.seed)
        training, validation, generators = configured_loaders(config)
        model = CharacterTransformerClassifier(metadata.model_config)
        optimizer = build_optimizer(model, config.optimizer)
        manager = CheckpointManager(directory)
        result = fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root,
                     manager=manager, generators=generators, device="cpu", until_epoch=until_epoch)
        return result, model, optimizer, generators, manager, sample_order(training)

    full, model_a, optimizer_a, generators_a, _, order_a = run(tmp_path / "full")
    rng_a = capture_random_state(device="cpu", generators=generators_a)
    partial, _, _, _, manager, first_order = run(tmp_path / "resumed", until_epoch=1)
    training, validation, generators = configured_loaders(config, seed=999)
    resumed, model_b, optimizer_b = resume_training(
        training, validation, metadata=metadata, artifact_root=root, manager=manager,
        generators=generators, device="cpu",
    )
    assert partial.completed_epochs == 1
    assert full.completed_epochs == resumed.completed_epochs == 3
    assert order_a == first_order + sample_order(training)
    assert numerical_history(full.state) == numerical_history(resumed.state)
    assert_nested_equal(model_a.state_dict(), model_b.state_dict())
    assert_nested_equal(dict(model_a.named_buffers()), dict(model_b.named_buffers()))
    assert_nested_equal(optimizer_a.state_dict(), optimizer_b.state_dict())
    assert_nested_equal(rng_a, capture_random_state(device="cpu", generators=generators))


def test_resume_rejects_mismatched_generators_and_keeps_rng(protocol, tmp_path):
    metadata, root = protocol
    _, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(rest[-1], expected_metadata=metadata, artifact_root=root)
    _, _, generators = loaders(999)
    before = capture_random_state(device="cpu", generators=generators)
    with pytest.raises(ValueError, match="generator"):
        restore_checkpoint(loaded, expected_metadata=metadata, artifact_root=root,
                           generators={"training": generators["training"]}, device="cpu")
    assert_nested_equal(before, capture_random_state(device="cpu", generators=generators))


@pytest.mark.parametrize("role", ["vocabulary", "label_encoder", "preprocessing_config",
                                  "split_train_validation", "split_test", "dataset_train_text",
                                  "dataset_test_labels"])
def test_changed_artifacts_are_rejected(protocol, tmp_path, role):
    metadata, root = protocol
    _, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(rest[-1], expected_metadata=metadata, artifact_root=root)
    (root / dict(metadata.artifacts)[role].path).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        validate_checkpoint(loaded.payload, expected_metadata=metadata, artifact_root=root)


def test_dataset_fingerprints_are_required(protocol, tmp_path):
    metadata, root = protocol
    _, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(rest[-1], expected_metadata=metadata, artifact_root=root)
    incomplete = replace(metadata, artifacts=tuple((role, fp) for role, fp in metadata.artifacts
                                                   if role != "dataset_train_text"))
    payload = dict(loaded.payload, metadata_json=incomplete.to_json())
    with pytest.raises(ValueError, match="dataset source fingerprints"):
        validate_checkpoint(payload, expected_metadata=incomplete, artifact_root=root)


def test_development_checkpoint_and_resume_without_raw_test_sources(protocol, tmp_path):
    metadata, root = protocol
    metadata = replace(metadata, training_config=replace(metadata.training_config, early_stopping_patience=5))
    artifacts = dict(metadata.artifacts)
    for role in ("dataset_test_text", "dataset_test_labels"):
        (root / artifacts[role].path).unlink()
    metadata = replace(metadata, artifacts=tuple(
        (role, item) for role, item in metadata.artifacts if not role.startswith("dataset_test_")
    ))
    protocol = metadata, root
    partial, *_, manager = start(protocol, tmp_path / "development", until_epoch=1)
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root, device="cpu")
    assert loaded.state == partial.state
    payload = torch.load(manager.root / loaded.generation.artifact.path, map_location="cpu", weights_only=True)
    assert validate_checkpoint(payload, expected_metadata=metadata, artifact_root=root)[1] == partial.state
    training, validation, generators = loaders()
    result, _, _ = resume_training(training, validation, metadata=metadata, artifact_root=root,
                                    manager=manager, generators=generators, device="cpu")
    assert result.completed_epochs == metadata.training_config.max_epochs


@pytest.mark.parametrize("role", ["dataset_train_text", "dataset_train_labels", "split_test",
                                  "split_train_validation", "vocabulary", "label_encoder",
                                  "preprocessing_config"])
def test_missing_development_fingerprints_are_rejected(protocol, tmp_path, role):
    metadata, root = protocol
    _, *_, manager = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root)
    artifacts = tuple((name, item) for name, item in metadata.artifacts if name != role)
    if role.startswith("dataset_train_"):
        incomplete = replace(metadata, artifacts=artifacts)
        payload = dict(loaded.payload, metadata_json=incomplete.to_json())
        with pytest.raises(ValueError, match="training dataset source fingerprints"):
            validate_checkpoint(payload, expected_metadata=incomplete, artifact_root=root)
    else:
        with pytest.raises(ValueError, match="required roles"):
            replace(metadata, artifacts=artifacts)


@pytest.mark.parametrize("role", ["dataset_train_text", "dataset_train_labels", "split_test",
                                  "dataset_test_text", "dataset_test_labels"])
@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_declared_fingerprints_are_always_verified(protocol, tmp_path, role, damage):
    metadata, root = protocol
    _, *_, manager = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root)
    path = root / dict(metadata.artifacts)[role].path
    if damage == "missing":
        path.unlink()
    else:
        path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or unreadable|mismatch"):
        validate_checkpoint(loaded.payload, expected_metadata=metadata, artifact_root=root)


@pytest.mark.parametrize("role", ["split_test", "dataset_train_text", "dataset_test_labels"])
def test_same_size_artifact_changes_fail_sha256(protocol, tmp_path, role):
    metadata, root = protocol
    _, *_, manager = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root)
    path = root / dict(metadata.artifacts)[role].path
    content = bytearray(path.read_bytes())
    content[0] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_checkpoint(loaded.payload, expected_metadata=metadata, artifact_root=root)


def test_reference_requires_deterministic_runtime(protocol, tmp_path):
    metadata, root = protocol
    torch.use_deterministic_algorithms(False)
    metadata = replace(metadata, runtime=experiments._collect_runtime("cpu"))
    training, validation, generators = loaders()
    model = CharacterTransformerClassifier(metadata.model_config)
    optimizer = build_optimizer(model, metadata.training_config.optimizer)
    with pytest.raises(ValueError, match="deterministic"):
        fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root,
            manager=CheckpointManager(tmp_path / "run"), generators=generators, device="cpu")


def test_cpu_inspection_of_cuda_metadata_does_not_initialize_cuda(protocol, tmp_path, monkeypatch):
    metadata, root = protocol
    _, *rest = start(protocol, tmp_path / "run", until_epoch=1)
    loaded = load_checkpoint(rest[-1], expected_metadata=metadata, artifact_root=root)
    # This is a structural fixture, not a CUDA hardware checkpoint.
    runtime = replace(metadata.runtime, resolved_device="cuda", cuda_device_index=0,
                      cuda_device_count=1, cuda_device_name="synthetic", cudnn_version=1)
    config = replace(metadata.training_config, device="cuda")
    cuda_metadata = replace(metadata, runtime=runtime, training_config=config)
    payload = copy.deepcopy(loaded.payload)
    payload["metadata_json"] = cuda_metadata.to_json()
    payload["state_json"] = replace(loaded.state, config=config).to_json()
    payload["random_state"]["device"] = "cuda"
    payload["random_state"]["torch_cuda"] = [payload["random_state"]["torch_cpu"].clone()]

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU inspection initialized CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    _, state = validate_checkpoint(payload, expected_metadata=cuda_metadata, artifact_root=root)
    assert state.completed_epochs == 1


def test_loader_and_resume_contracts(protocol, tmp_path):
    metadata, root = protocol
    result, model, optimizer, training, validation, generators, manager = start(
        protocol, tmp_path / "run", until_epoch=1)
    with pytest.raises(ValueError, match="explicit"):
        fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root, manager=manager,
            generators=generators, device="cpu")
    with pytest.raises(ValueError, match="named"):
        fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root, manager=manager,
            generators={"training": generators["validation"]}, device="cpu", state=result.state)
    with torch.no_grad():
        next(model.parameters()).add_(1)
    with pytest.raises(ValueError, match="differs"):
        fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root, manager=manager,
            generators=generators, device="cpu", state=result.state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is unavailable")
def test_cuda_round_trip_and_resume(protocol, tmp_path):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        pytest.skip("Strict CUDA resume requires CUBLAS_WORKSPACE_CONFIG before CUDA initialization")
    saved = capture_random_state(device="cuda")
    try:
        cpu_metadata, root = protocol
        seed_everything(42, device="cuda", deterministic=True)
        metadata = replace(cpu_metadata, training_config=replace(cpu_metadata.training_config, device="cuda"),
                           runtime=experiments._collect_runtime("cuda"))
        training, validation, generators = loaders()
        model = CharacterTransformerClassifier(metadata.model_config).to("cuda")
        optimizer = build_optimizer(model, metadata.training_config.optimizer)
        manager = CheckpointManager(tmp_path / "cuda")
        result = fit(model, training, validation, optimizer, metadata=metadata, artifact_root=root,
                     manager=manager, generators=generators, device="cuda", until_epoch=1)
        loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=root)
        assert loaded.payload["random_state"]["torch_cuda"]
        new_training, new_validation, new_generators = loaders(999)
        restored_once = restore_checkpoint(loaded, expected_metadata=metadata, artifact_root=root,
                                           generators=new_generators, device="cuda")
        assert_nested_equal(capture_random_state(device="cuda", generators=new_generators),
                            loaded.payload["random_state"])
        assert all(v["exp_avg"].device.type == "cuda" for v in restored_once.optimizer.state.values())
        resumed, restored, restored_optimizer = resume_training(
            new_training, new_validation, metadata=metadata, artifact_root=root, manager=manager,
            generators=new_generators, device="cuda", until_epoch=2)
        assert result.completed_epochs == 1 and resumed.completed_epochs == 2
        assert next(restored.parameters()).device.type == "cuda"
        assert all(v["exp_avg"].device.type == "cuda" for v in restored_optimizer.state.values())
        with pytest.raises(ValueError, match="device"):
            validate_checkpoint(loaded.payload, expected_metadata=metadata, artifact_root=root, device="cpu")
    finally:
        restore_random_state(saved, device="cuda")
