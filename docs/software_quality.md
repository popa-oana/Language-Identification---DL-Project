# Software Testing and Coverage

## 1. Scope

The automated suite validates language-code handling, source loading, manifest relationships, normalization, vocabulary and label mappings, tokenization, collation, datasets, DataLoaders and the character Transformer components. Unit tests use small controlled inputs. Integration tests exercise connected pipeline components and repository manifests. Synthetic end-to-end fixtures test the path from records to batches without downloading the corpus.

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

### Stage 5 evidence

The [historical coverage table](../results/model_architecture/tables/historical_coverage.csv)
records identical counts for the baseline and post-consolidation Windows
CPU audits. Production code covered 1,476 of 1,509 statements and 627 of
660 branches. No lines were excluded.

| Scope | Statement coverage | Branch coverage |
|---|---:|---:|
| Production code | 97.81% | 95.00% |
| Model components | 100.00% | 97.96% |

Combined production coverage was 96.96%, calculated from covered statements
and branches together. Model coverage included 427 of 427 statements and
192 of 196 branches. These figures come from the historical CPU audit.

The post-consolidation audit collected 1,030 cases, with 1,022 passed and
8 CUDA-dependent cases skipped. The 8 selected cases passed separately on
a Colab Tesla T4. The [CUDA results](../results/model_architecture/tables/cuda_test_validation.csv)
and [validation metadata](../results/model_architecture/metadata/validation.json)
record the dedicated run. Together the executions cover the consolidated
case inventory. They do not represent a single full-suite run or a CUDA
coverage measurement.

The model tests include masking, numerical references, gradients,
serialization and seeded behavior. The [functional validation table](../results/model_architecture/tables/functional_validation.csv)
records the separate synthetic architecture checks. Predictive quality
and training convergence remain to be evaluated.

## 4. Running tests

From the repository root in the existing virtual environment, run

```powershell
python -m pytest -p no:cacheprovider -q
```

The Stage 4 documentation audit passed all 531 tests on Python 3.12.10 and PyTorch 2.9.1+cpu. The audit used a temporary directory outside the checkout for pytest files. No tests were skipped or failed.

## 5. Interpretation

Coverage measures execution of code paths and does not prove correctness for all inputs. Real-data validation is documented separately in [Data Preprocessing and Validation](data_preprocessing.md).

## 6. Stage 6.8 training infrastructure validation

The final Kaggle CUDA execution passed 1,654/1,654 tests with no failures or
skips. Windows and independent Linux validation also completed. Coverage
over the production package was 94.54% for statements, 88.31% for branches
and 92.76% combined. These values describe the final Kaggle execution.
Earlier CPU coverage figures above refer to different source and test scopes.

The statement and branch results are below the historical 95% and 90%
targets, respectively. Coverage measures executed paths and does not establish
predictive quality. The audit used
synthetic training and evaluation fixtures. Checkpoint persistence and
epoch-boundary resumption across independent Kaggle sessions passed 14/14
equivalence checks over three synthetic epochs. The comparison covered
model and optimizer state, random state and numeric training history, excluding training and validation execution times. Exact
equivalence applies to the recorded configuration and environment. It does
not establish bitwise identity across hardware or library versions.

The checkpoint evidence is preserved in
`Stage-6.8-Kaggle-Checkpoint-Final-Audit.zip`. Predictive training and
held-out evaluation remain pending.
