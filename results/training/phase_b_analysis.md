# Stage 6.10 — Phase B: Comparative Experimental Analysis

## Sources and selection

The nine consolidated runs are compared at the checkpoint selected by maximum
validation macro-F1. Accuracy and loss are taken from the selected epoch's
original log, which records six decimal places. Selected macro-F1 uses the
full precision of `experiment_summary.json`. Learning curves use the logged
values. Parameter counts come from the Stage 5 `parameter_counts.csv`.
Elapsed seconds are the recorded experiment durations in the original export
manifests. They include the completed run and are not normalized per epoch.

## Pilot

Tiny, batch 32, achieved the highest observed macro-F1 (96.0086%) among the
four Pilot runs. Small batch 32 achieved 95.7907% versus 95.6841% for batch 64,
a difference of 0.1067 percentage points. Batch 64 had lower selected
validation loss and a shorter recorded duration. Both Small runs selected
epoch 5 and stopped after epoch 8. The comparison uses one seed and 20
languages, so its ranking may not transfer to the Full scope.

## Full architecture comparison

At seed 42, Tiny obtained 88.6172% validation macro-F1 with 711,979 trainable
parameters. Small obtained 88.3459% with 1,621,739 parameters, and Medium
obtained 88.2049% with 4,821,739 parameters. Small had the lowest selected
validation loss (0.422529). Tiny was the approved primary reference based on
the observed validation performance and model size.

The recorded elapsed times were 2,377.48 s, 3,274.87 s and 15,536.64 s for
Tiny, Small and Medium respectively. The runs completed 20, 12 and 16 epochs.
These are observed wall-clock durations from Kaggle sessions. They do not
measure controlled per-epoch throughput or isolate hardware variability.
The architecture comparison uses one seed per profile.

## Full Tiny seed stability

For seeds 42, 123 and 2026, mean validation accuracy was 88.4001% with sample
SD 0.2419 percentage points. Mean macro-F1 was 88.5088% with sample SD
0.2566 percentage points and range 0.4777 percentage points. The validation
loss mean was 0.442993 with sample SD 0.008500 and range 0.015823.
Sample SD uses the denominator n − 1. Three runs provide a descriptive measure
of variation on the fixed validation split. The macro-F1 range is comparable
to the observed differences between architectures at seed 42.

The approved reference remains Full Tiny, seed 42, run 001, best epoch 18.
Seeds 123 and 2026 are stability replications. Held-out performance remains
unmeasured in this phase.

## Reproduction

From the repository root, run the following command using the project's
environment. Choose an output directory outside `results/training`.

```text
python -B results/training/tools/analyze_training.py --output-dir <output-directory>
```

The script checks the consolidated inventory and the architecture parameter
table, then writes seven CSV tables and eight figures in PNG and PDF formats.
It uses Python's standard library and Matplotlib. The verified exports were
produced with Python 3.12.10 and Matplotlib 3.11.2. Byte-identical rendering
was verified in two runs in this environment. Rendering can vary with fonts,
platform and library versions. No training, inference or test data is used.
