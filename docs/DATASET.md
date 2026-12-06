# Real-data demonstration protocol

## Primary dataset: UCI Bank Marketing

Use the `bank-additional-full.csv` file from the UCI Bank Marketing dataset. It records real Portuguese-bank telemarketing campaigns from May 2008 to November 2010. The target is whether a client subscribed to a term deposit. The dataset is published under CC BY 4.0; cite Moro, Rita, and Cortez (2014), DOI: `10.24432/C5K306`.

Why it fits SegmentLens:

- It is a real, documented classification task rather than generated rows.
- It has enough records for a held-out audit set and meaningful uncertainty estimates.
- `job` creates real operational subgroups for exploratory segment analysis.
- The target is imbalanced, making accuracy-only gates misleading.

## Reproducible protocol

1. Install optional dependencies: `python -m pip install -e '.[real-data]'`.
2. Build real paired predictions: `python scripts/run_bank_marketing.py`.
3. Audit them: `segmentlens data/paired_bank_marketing.csv --policy policy.example.json`.
4. Record the generated report hashes, policy version, code commit, package version and split rule.

The preparation script uses chronological source order: the first 75% is training and the final 25% is held out for audit. It deliberately excludes `duration`, since call duration is known only after a call and would be target leakage in a pre-call deployment setting.

The baseline is logistic regression; the candidate is class-weighted logistic regression. This yields two genuinely trained models evaluated against the same real held-out examples. A candidate need not be better—the point of the gate is to judge the release evidence honestly.

## Evaluation evidence

Use real paired model predictions for the case study. Separately, use controlled fault injection on these real predictions to estimate detection power and clean-run false-alarm rates. Fault injection changes only candidate predictions, never labels or source records. It provides controlled evidence, but does not replace a natural-regression case study.

The power experiment uses `policy.regression-evaluation.json`. That policy deliberately sets absolute quality floors to zero, so it measures the error rate of the *paired regression detector* rather than conflating it with whether the baseline itself meets a deployment-quality standard. The deployment report continues to use the stricter `policy.example.json` (or a separately approved, validation-set-derived policy).
