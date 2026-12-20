# E05 validation results - erratum

**Date:** 2026-12-20. Recorded during the owner-approved final
reproducibility audit at implementation revision `07548ea`.

## Corrected display value

The classification-quality table in the preserved
[E05 validation report](onnx_e05_validation_results.md) displays 89.1679%
for macro precision of INT8 A (`linear`) at batch size 32. The correct
four-decimal percentage is **89.1678%**.

| Model | Batch size | Metric | Published display (%) | Correct display (%) |
|---|---:|---|---:|---:|
| INT8 A (`linear`) | 32 | Macro precision | 89.1679 | 89.1678 |

The authoritative [global metrics CSV](../results/onnx_e05/validation/run001/global_metrics.csv)
contains `macro_precision = 0.8916784986162263` for the row with
`batch_size = 32`, `model = linear` and `total_support = 23276`.
Multiplication by 100 gives 89.16784986162263%, which rounds to 89.1678%
at four decimal places. The full-precision value also agrees with the
[frozen E05 selection manifest](../results/onnx_e05/selection/freeze_manifest.json).

The correction concerns only the displayed precision value; it does not
change any measured prediction, metric in the numerical CSV, model identity,
selection decision or deployment conclusion. No inference or training was
performed for this erratum.

## Preservation and verification

The historical report and numerical CSV retain their original bytes and
SHA-256 fingerprints. The [E05 selection integrity manifest](../results/onnx_e05/selection/integrity_manifest.json)
and [validation compact inventory](../results/onnx_e05/validation/run001/compact_integrity_manifest.json)
remain unchanged.

| Preserved file | SHA-256 |
|---|---|
| `docs/onnx_e05_validation_results.md` | `f0e7e6267c496e019e4036ca22847bef25e0dd4f82f05efa99470c1d20e7664b` |
| `results/onnx_e05/validation/run001/global_metrics.csv` | `c821aade25e1818531fce88245ce46ab2eef96a441d51d95777d30e6acb12bb2` |

Use the corrected value in any subsequent scientific report or presentation.
