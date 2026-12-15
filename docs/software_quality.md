# Software Testing and Coverage

## 1. Scope

The automated suite validates language-code handling, source loading, manifest relationships, normalization, vocabulary and label mappings, tokenization, collation, datasets and DataLoaders. Unit tests use small controlled inputs. Integration tests exercise connected pipeline components and repository manifests. Synthetic end-to-end fixtures test the path from records to batches without downloading the corpus.

## 2. Test strategy

Tests check invalid input, Unicode behavior, deterministic ordering, serialization round trips, tensor types and shapes, padding masks, prefix truncation and partition isolation. Multiprocessing tests compare worker configurations and seeded loader behavior. Reproducibility is scoped to the tested environment and does not guarantee identical random sequences across platforms or PyTorch versions.

## 3. Coverage comparison

The reference coverage measurement covers production code in `src/language_identification/`. Tests and external libraries are outside the measured source scope. No production statements or branches were artificially excluded.

| Metric | Baseline | Consolidated | Change (percentage points) |
|---|---:|---:|---:|
| Statement coverage | 92.89% | 96.95% | +4.06 |
| Branch coverage | 85.15% | 93.75% | +8.60 |
| Combined coverage | 90.57% | 95.99% | +5.42 |

Statement coverage measures executed statements. Branch coverage measures exercised control-flow destinations. Combined coverage counts covered statements and branch opportunities together. The comparison corresponds to baseline `59f175fcabb987ff86f9c4893de0e5684153f830` and consolidated implementation `1ca37f0991711099d919a87f45c3eb920caae90c`. The suite gained 58 tests. The targets of at least 95% statement coverage and 90% branch coverage were achieved.

These are the recorded Stage 4.9 measurements. The original coverage archive and reports were not available during the documentation audit, so their bytes and checksum could not be independently verified here. No coverage report was reconstructed or remeasured.

## 4. Running tests

From the repository root in the existing virtual environment, run

```powershell
python -m pytest -p no:cacheprovider -q
```

The final documentation audit passed all 531 tests on Python 3.12.10 and PyTorch 2.9.1+cpu. The audit used a temporary directory outside the checkout for pytest files. No tests were skipped or failed.

## 5. Interpretation

Coverage measures execution of code paths and does not prove correctness for all inputs. Real-data validation is documented separately in [Data Preprocessing and Validation](data_preprocessing.md).
