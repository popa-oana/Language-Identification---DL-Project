# E07 - local validation cohort audit

The approved [protocol](diacritic_robustness_protocol.md) was applied to the
fixed validation split before any paired model inference on 2026-12-20.
The original WiLI ZIP was independently verified by MD5
`3dc5bd41587811ad6b0d04ae2f235f84` and SHA-256
`727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f`.
Only the two original training members were opened. The approved freeze,
EDA script table, archived Transformer checkpoint, FastText ft_base binary
and corrected wheel were verified. No official test member was accessed.

| Cohort property | Measured count |
|---|---:|
| Validation examples | 23,276 |
| Validation classes | 235 |
| Eligible classes | 120 |
| Examples in eligible classes | 12,056 |
| Effectively modified examples in eligible classes | 10,541 |
| Unmodified examples in eligible classes | 1,515 |
| Excluded classes (non-Latin dominant) | 84 |
| Excluded classes (less than 20 modified) | 31 |
| Excluded examples | 11,220 |
| Eligible original texts truncated at 512 code points | 2,040 |
| Eligible stripped prefixes shorter than original prefix | 473 |

The change-only cohort covers the same 120 classes. Every class met the
minimum twenty changed-prefix criterion. The complete class membership and
exclusion reasons are available in the
[cohort class table](../results/diacritic_robustness/cohort_audit001/cohort_by_language.csv).
Non-Latin-dominant classes were not transformed; their modified count is
zero by construction, not a measured absence of diacritics. Original
prefixes are never refilled after removal of marks.

The [summary](../results/diacritic_robustness/cohort_audit001/cohort_summary.json)
and [manifest](../results/diacritic_robustness/cohort_audit001/run_manifest.json)
record the cohort fingerprint, model identities and source hashes.
The membership table includes example IDs and prefix hashes and is retained
outside Git. It was independently reconstructed twice on Windows
(Python 3.12.10, Unicode 15.0.0), yielding the same SHA-256
`57b8631b636bf7937e0c968246d874a7e10a4fa5ceeb6bb8cba6e159dddff234`.

This pre-inference audit did not itself measure classification performance.
The authorized private [Kaggle CPU execution](diacritic_robustness_kaggle.md)
subsequently reproduced the membership SHA-256 and completed the paired
experiment. See the separately integrated
[results and independent audit](diacritic_robustness_results.md).
