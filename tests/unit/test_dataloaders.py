"""Tests for CPU tensor collation and reproducible PyTorch DataLoaders."""

from __future__ import annotations

import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from language_identification.data.dataloaders import (
    ExperimentDataLoaders,
    LanguageIdentificationCollator,
    build_data_loaders,
)
from language_identification.data.dataset import EncodedSample, LanguageIdentificationDataset
from language_identification.data.manifests import ExperimentScope
from language_identification.data.pipeline import ExperimentDatasets
from language_identification.data.wili import WiliSample
from language_identification.preprocessing import (
    CharacterLevelTokenizer,
    CharacterVocabulary,
    LanguageLabelEncoder,
)


def _experiment_datasets(training_size: int = 8) -> ExperimentDatasets:
    training_samples = tuple(
        WiliSample(
            f"train:{index + 1:06d}",
            "abca" if index % 2 == 0 else "bcab",
            "eng" if index % 2 == 0 else "fra",
        )
        for index in range(training_size)
    )
    vocabulary = CharacterVocabulary.from_texts(sample.text for sample in training_samples)
    label_encoder = LanguageLabelEncoder.from_labels(sample.label for sample in training_samples)
    tokenizer = CharacterLevelTokenizer(vocabulary)

    def dataset(prefix: str, count: int) -> LanguageIdentificationDataset:
        samples = tuple(
            WiliSample(
                f"{prefix}:{index + 1:06d}",
                "abca" if index % 2 == 0 else "bcab",
                "eng" if index % 2 == 0 else "fra",
            )
            for index in range(count)
        )
        return LanguageIdentificationDataset(samples, tokenizer, label_encoder)

    return ExperimentDatasets(
        scope=ExperimentScope.FULL,
        vocabulary=vocabulary,
        label_encoder=label_encoder,
        tokenizer=tokenizer,
        training=LanguageIdentificationDataset(
            training_samples, tokenizer, label_encoder
        ),
        validation=dataset("validation", 3),
        official_test=dataset("test", 3),
        non_overlapping_test=dataset("test", 2),
    )


def test_collator_builds_cpu_tensors_with_expected_types_shapes_and_ids() -> None:
    collator = LanguageIdentificationCollator(vocab_size=6, num_classes=2, max_length=3)
    batch = collator(
        [
            EncodedSample("train:000001", [2, 3, 1, 4], 1),
            EncodedSample("train:000002", [4], 0),
        ]
    )

    assert batch["input_ids"].dtype is torch.long
    assert batch["attention_mask"].dtype is torch.bool
    assert batch["labels"].dtype is torch.long
    assert batch["original_lengths"].dtype is torch.long
    assert batch["lengths"].dtype is torch.long
    assert all(
        batch[key].device.type == "cpu"
        for key in ("input_ids", "attention_mask", "labels", "original_lengths", "lengths")
    )
    assert tuple(batch["input_ids"].shape) == (2, 3)
    assert tuple(batch["attention_mask"].shape) == (2, 3)
    assert tuple(batch["labels"].shape) == (2,)
    assert batch["input_ids"].tolist() == [[2, 3, 1], [4, 0, 0]]
    assert batch["attention_mask"].tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    assert batch["labels"].tolist() == [1, 0]
    assert batch["original_lengths"].tolist() == [4, 1]
    assert batch["lengths"].tolist() == [3, 1]
    assert batch["sample_ids"] == ["train:000001", "train:000002"]


def test_collator_accepts_unknown_only_sequences_and_generator_batches() -> None:
    collator = LanguageIdentificationCollator(vocab_size=4, num_classes=1)
    samples = (item for item in [EncodedSample("test:000001", [1, 1], 0)])
    batch = collator(samples)
    assert batch["input_ids"].tolist() == [[1, 1]]
    assert batch["attention_mask"].tolist() == [[True, True]]


def test_collator_rejects_empty_batches_and_wrong_sample_types() -> None:
    collator = LanguageIdentificationCollator(vocab_size=4, num_classes=1)
    with pytest.raises(ValueError, match="empty batch"):
        collator([])
    with pytest.raises(TypeError, match="EncodedSample"):
        collator([object()])  # type: ignore[list-item]


@pytest.mark.parametrize("samples", ["abc", b"abc", None])
def test_collator_rejects_non_sample_iterables(samples) -> None:
    collator = LanguageIdentificationCollator(vocab_size=4, num_classes=1)
    with pytest.raises(TypeError, match="iterable of EncodedSample"):
        collator(samples)


def test_collator_rejects_empty_sample_id() -> None:
    collator = LanguageIdentificationCollator(vocab_size=4, num_classes=1)
    with pytest.raises(ValueError, match="invalid sample_id"):
        collator([EncodedSample("", [2], 0)])


@pytest.mark.parametrize("timeout", [True, "30", None])
def test_loader_factory_rejects_non_numeric_timeout(timeout) -> None:
    with pytest.raises(TypeError, match="worker_timeout"):
        build_data_loaders(_experiment_datasets(), worker_timeout=timeout)


def test_loader_factory_rejects_invalid_objects_and_context() -> None:
    datasets = _experiment_datasets()
    with pytest.raises(TypeError, match="ExperimentDatasets"):
        build_data_loaders(None)
    with pytest.raises(TypeError, match="context name or BaseContext"):
        build_data_loaders(datasets, num_workers=1, multiprocessing_context=object())
    with pytest.raises(TypeError, match="experiment partitions"):
        build_data_loaders(replace(datasets, validation=object()))


@pytest.mark.parametrize("label_id", [-1, 2, True, 1.5])
def test_collator_rejects_invalid_class_ids(label_id: object) -> None:
    collator = LanguageIdentificationCollator(vocab_size=5, num_classes=2)
    sample = EncodedSample("test:000001", [2], label_id)  # type: ignore[arg-type]
    error = TypeError if type(label_id) is not int else ValueError
    with pytest.raises(error, match="Label ID"):
        collator([sample])


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("vocab_size", 1, ValueError),
        ("vocab_size", 0, ValueError),
        ("vocab_size", True, TypeError),
        ("num_classes", 0, ValueError),
        ("num_classes", False, TypeError),
        ("max_length", -1, ValueError),
        ("max_length", 1.5, TypeError),
    ],
)
def test_collator_rejects_invalid_configuration(
    field: str, value: object, error: type[Exception]
) -> None:
    kwargs = {"vocab_size": 4, "num_classes": 2, "max_length": 512}
    kwargs[field] = value
    with pytest.raises(error):
        LanguageIdentificationCollator(**kwargs)  # type: ignore[arg-type]


def test_collator_is_pickleable() -> None:
    collator = LanguageIdentificationCollator(vocab_size=5, num_classes=2, max_length=7)
    restored = pickle.loads(pickle.dumps(collator))
    assert restored == collator
    restored_batch = restored([EncodedSample("test:000001", [1], 0)])
    expected_batch = collator([EncodedSample("test:000001", [1], 0)])
    assert restored_batch["input_ids"].equal(expected_batch["input_ids"])
    assert restored_batch["attention_mask"].equal(expected_batch["attention_mask"])


def test_loader_factory_uses_expected_samplers_and_retains_incomplete_batches() -> None:
    loaders = build_data_loaders(_experiment_datasets(), batch_size=3, seed=13)
    assert isinstance(loaders, ExperimentDataLoaders)
    assert isinstance(loaders.training.sampler, RandomSampler)
    assert isinstance(loaders.validation.sampler, SequentialSampler)
    assert isinstance(loaders.official_test.sampler, SequentialSampler)
    assert isinstance(loaders.non_overlapping_test.sampler, SequentialSampler)
    assert all(
        loader.drop_last is False
        for loader in (
            loaders.training,
            loaders.validation,
            loaders.official_test,
            loaders.non_overlapping_test,
        )
    )
    assert loaders.training.batch_size == 3
    assert loaders.training.num_workers == 0
    assert len(list(loaders.training)) == 3
    assert len(list(loaders.validation)) == 1


def test_each_loader_uses_an_independent_generator() -> None:
    loaders = build_data_loaders(_experiment_datasets(), seed=42)
    generators = [
        loader.generator
        for loader in (
            loaders.training,
            loaders.validation,
            loaders.official_test,
            loaders.non_overlapping_test,
        )
    ]
    assert len({id(generator) for generator in generators}) == 4
    assert len({generator.initial_seed() for generator in generators}) == 4


def _sample_ids(loader) -> list[str]:
    return [sample_id for batch in loader for sample_id in batch["sample_ids"]]


def test_training_shuffle_is_reproducible_across_loaders_and_epochs() -> None:
    first = build_data_loaders(_experiment_datasets(10), batch_size=3, seed=91).training
    second = build_data_loaders(_experiment_datasets(10), batch_size=3, seed=91).training

    assert isinstance(first.sampler, RandomSampler)
    assert isinstance(second.sampler, RandomSampler)
    first_initial = first.generator.get_state().clone()
    second_initial = second.generator.get_state().clone()
    assert torch.equal(first_initial, second_initial)
    first_epoch_one = _sample_ids(first)
    first_after_one = first.generator.get_state().clone()
    first_epoch_two = _sample_ids(first)
    first_after_two = first.generator.get_state().clone()
    second_epoch_one = _sample_ids(second)
    assert torch.equal(first_after_one, second.generator.get_state())
    second_epoch_two = _sample_ids(second)
    assert torch.equal(first_after_two, second.generator.get_state())

    expected_ids = {f"train:{index:06d}" for index in range(1, 11)}
    for epoch in (first_epoch_one, first_epoch_two, second_epoch_one, second_epoch_two):
        assert set(epoch) == expected_ids
        assert len(epoch) == len(expected_ids)
    assert first_epoch_one == second_epoch_one
    assert first_epoch_two == second_epoch_two
    assert not torch.equal(first_initial, first_after_one)
    assert not torch.equal(first_after_one, first_after_two)


def test_evaluation_loaders_preserve_order_and_cover_every_sample_once() -> None:
    loaders = build_data_loaders(_experiment_datasets(), batch_size=2)
    assert _sample_ids(loaders.validation) == [
        "validation:000001",
        "validation:000002",
        "validation:000003",
    ]
    assert _sample_ids(loaders.official_test) == [
        "test:000001",
        "test:000002",
        "test:000003",
    ]
    assert _sample_ids(loaders.non_overlapping_test) == [
        "test:000001",
        "test:000002",
    ]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"batch_size": 0}, ValueError),
        ({"batch_size": True}, TypeError),
        ({"max_length": 0}, ValueError),
        ({"max_length": True}, TypeError),
        ({"seed": -1}, ValueError),
        ({"seed": True}, TypeError),
        ({"seed": "42"}, TypeError),
        ({"num_workers": -1}, ValueError),
        ({"num_workers": True}, TypeError),
        ({"pin_memory": 1}, TypeError),
        ({"worker_timeout": 0}, ValueError),
        ({"worker_timeout": float("inf")}, ValueError),
        ({"multiprocessing_context": "spawn"}, ValueError),
    ],
)
def test_loader_factory_rejects_invalid_configuration(
    kwargs: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        build_data_loaders(_experiment_datasets(), **kwargs)  # type: ignore[arg-type]


def test_loader_factory_rejects_partitions_with_different_mappings() -> None:
    datasets = _experiment_datasets()
    other_vocabulary = CharacterVocabulary.from_texts(["xyz"])
    other_tokenizer = CharacterLevelTokenizer(other_vocabulary)
    other_dataset = LanguageIdentificationDataset(
        [WiliSample("validation:000001", "xyz", "eng")],
        other_tokenizer,
        datasets.label_encoder,
    )
    datasets = ExperimentDatasets(
        scope=datasets.scope,
        vocabulary=datasets.vocabulary,
        label_encoder=datasets.label_encoder,
        tokenizer=datasets.tokenizer,
        training=datasets.training,
        validation=other_dataset,
        official_test=datasets.official_test,
        non_overlapping_test=datasets.non_overlapping_test,
    )
    with pytest.raises(ValueError, match="share the experiment's fixed mappings"):
        build_data_loaders(datasets)


def test_loader_factory_requires_declared_vocabulary_to_match_tokenizer() -> None:
    datasets = _experiment_datasets()
    different_vocabulary = CharacterVocabulary.from_texts(["xyz"])
    assert different_vocabulary.size == datasets.vocabulary.size
    assert different_vocabulary.token_to_id != datasets.vocabulary.token_to_id
    invalid = replace(datasets, vocabulary=different_vocabulary)

    with pytest.raises(ValueError, match="same object used by its tokenizer"):
        build_data_loaders(invalid)


def test_loader_factory_accepts_maximum_seed_and_increments_without_overflow() -> None:
    maximum_seed = (1 << 64) - 4
    loaders = build_data_loaders(_experiment_datasets(), seed=maximum_seed)
    assert [
        loader.generator.initial_seed()
        for loader in (
            loaders.training,
            loaders.validation,
            loaders.official_test,
            loaders.non_overlapping_test,
        )
    ] == [maximum_seed, maximum_seed + 1, maximum_seed + 2, maximum_seed + 3]


@pytest.mark.parametrize("seed", [1 << 64, (1 << 64) - 3, (1 << 64) - 1])
def test_loader_factory_rejects_seeds_that_overflow_any_loader(
    seed: int,
) -> None:
    with pytest.raises(ValueError, match="four DataLoader generators"):
        build_data_loaders(_experiment_datasets(), seed=seed)


def test_data_and_preprocessing_package_imports_do_not_load_pytorch() -> None:
    root = Path(__file__).resolve().parents[2]
    script = (
        "import sys; sys.path.insert(0, 'src'); "
        "import language_identification.data; "
        "import language_identification.preprocessing; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        check=True,
        timeout=20,
    )


def test_dataloader_spawn_workers_consume_batches_with_pickled_components() -> None:
    datasets = _experiment_datasets(5)
    single_process_batches = list(
        build_data_loaders(datasets, batch_size=2, seed=7).validation
    )
    spawn_loaders = build_data_loaders(
        datasets,
        batch_size=2,
        seed=7,
        num_workers=2,
        multiprocessing_context="spawn",
        worker_timeout=30,
    )
    batches = list(spawn_loaders.validation)
    assert len(batches) == 2
    assert _sample_ids(spawn_loaders.validation) == [
        "validation:000001",
        "validation:000002",
        "validation:000003",
    ]
    assert len(single_process_batches) == len(batches)
    for single_batch, spawn_batch in zip(single_process_batches, batches, strict=True):
        for field in (
            "input_ids",
            "attention_mask",
            "labels",
            "original_lengths",
            "lengths",
        ):
            assert single_batch[field].equal(spawn_batch[field])
        assert single_batch["sample_ids"] == spawn_batch["sample_ids"]
    assert all(batch["input_ids"].device.type == "cpu" for batch in batches)
