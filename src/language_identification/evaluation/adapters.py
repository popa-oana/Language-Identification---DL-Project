"""CPU inference adapters sharing the same normalized source prefix."""

from __future__ import annotations

from collections.abc import Sequence

from language_identification.evaluation.comparison import EvaluationRecord, LabelPrediction
from language_identification.evaluation.inputs import prepare_input
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.vocabulary import CharacterVocabulary


def transformer_predictions(model, records: Sequence[EvaluationRecord], vocabulary: CharacterVocabulary,
                            num_classes: int, *, batch_size: int = 32) -> tuple[LabelPrediction, ...]:
    """Run FP32 CPU inference with dynamic right padding and first-maximum ties."""
    import torch
    from language_identification.data.collation import collate_token_sequences

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Transformer must be on CPU in FP32.")
    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            prefixes = [prepare_input(r.text).prefix for r in batch]
            ids = [[vocabulary.get_id(c) for c in prefix] for prefix in prefixes]
            padded = collate_token_sequences(ids, vocab_size=len(vocabulary), max_length=512)
            logits = model(torch.tensor(padded.input_ids, dtype=torch.long),
                           torch.tensor(padded.attention_mask, dtype=torch.bool))
            if logits.shape != (len(batch), num_classes) or not torch.isfinite(logits).all():
                raise ValueError("Transformer logits must be finite and have shape [B, C].")
            result.extend(LabelPrediction(r.sample_id, r.true_label_id, p)
                          for r, p in zip(batch, logits.argmax(dim=1).tolist(), strict=True))
    return tuple(result)


def fasttext_predictions(model, records: Sequence[EvaluationRecord], encoder: LanguageLabelEncoder,
                         *, batch_size: int = 32) -> tuple[LabelPrediction, ...]:
    """Use full native class scores and the fixed-ID tie rule."""
    from language_identification.baselines.fasttext import DevelopmentRecord, predict_ids

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive.")
    prepared = [DevelopmentRecord(r.sample_id, r.true_label_id, prepare_input(r.text)) for r in records]
    ids = predict_ids(model, prepared, encoder, batch_size=batch_size)
    return tuple(LabelPrediction(r.sample_id, r.true_label_id, p) for r, p in zip(records, ids, strict=True))


def measure_efficiency(records, transformer, fasttext) -> dict:
    """Measure end-to-end adapters on the first 1,000 sorted validation IDs."""
    import time
    import numpy as np

    cohort = sorted(records, key=lambda r: r.sample_id)[:1000]
    if len(cohort) != 1000 or len({r.sample_id for r in cohort}) != 1000:
        raise ValueError("Efficiency measurement requires 1,000 unique validation IDs.")
    output = {"cohort_ids": [r.sample_id for r in cohort], "warmup_examples": 50,
              "timed_passes": 5, "timing_boundary": "normalization, encoding, prediction and label mapping",
              "models": {}}
    for name, predict in (("transformer", transformer), ("fasttext", fasttext)):
        measurements = {}
        for size in (1, 32):
            predict(cohort[:50], size)
            durations, total = [], []
            for _ in range(5):
                start = time.perf_counter()
                for offset in range(0, len(cohort), size):
                    tick = time.perf_counter()
                    predict(cohort[offset:offset + size], size)
                    if size == 1:
                        durations.append(time.perf_counter() - tick)
                total.append(time.perf_counter() - start)
            measurements[str(size)] = {"pass_seconds": total, "examples_per_second": 1000 * 5 / sum(total)}
            if size == 1:
                measurements[str(size)].update(median_ms=float(np.median(durations) * 1000),
                                               p95_ms=float(np.quantile(durations, .95) * 1000))
        output["models"][name] = measurements
    return output
