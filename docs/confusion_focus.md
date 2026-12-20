# Focused confusion figures

The figures below reuse the four approved Stage 6.14 aggregated confusion
matrices, not official test texts or new predictions. The input files are
checked against the original run manifest. Select the ten directed,
off-diagonal language pairs with highest combined official error counts
across the two models; resolve ties alphabetically. Plot the union of their
12 languages for both models and scopes in the same order and on a common
0-56.4% color scale. The full true-language support is the denominator,
including predictions outside the displayed subset. Gray diagonal cells
are deliberately omitted; blank off-diagonal cells are zero.

- Official: [PNG](../results/confusion_focus/official_confusion_focus.png), [PDF](../results/confusion_focus/official_confusion_focus.pdf).
- Non-overlap: [PNG](../results/confusion_focus/non_overlap_confusion_focus.png), [PDF](../results/confusion_focus/non_overlap_confusion_focus.pdf).
- [Directed error counts and row rates](../results/confusion_focus/top_directed_pairs.csv).
- [Integrity manifest](../results/confusion_focus/integrity_manifest.json).

The figures are descriptive, focus on the observed largest confusions, and
must not be interpreted as a complete confusion matrix or an independently
selected sample of languages. Reproduce in a new output directory:

```powershell
& .\.venv\Scripts\python.exe -B scripts/plot_confusion_focus.py --output "$env:TEMP\confusion-focus-reproduction"
```
