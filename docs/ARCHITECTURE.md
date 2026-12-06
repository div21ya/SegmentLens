# Architecture and research boundary

## Data flow

```text
Paired CSV + versioned policy
          |
          v
validation -> metrics/intervals -> paired comparison -> multiplicity correction
          |                              |                    |
          +------------------------------+--------------------+
                                         v
                           deterministic verdict + lineage
                                         |
                                         v
                             JSON / HTML report / CI exit code
```

The `segmentlens` package is deliberately layered:

- `models`: immutable domain records.
- `statistics`: pure statistical functions with no file/UI dependencies.
- `audit`: policy application, findings, verdict and lineage.
- `io`, `report`, `cli`: infrastructure and presentation.
- `experiments`: controlled fault injection for evaluation only.
- `storage`: immutable SQLite audit snapshots, separate from statistical logic.
- `runner`: controlled baseline/candidate training that emits paired predictions.
- `api`: validated FastAPI adapter; it does not contain statistical policy logic.

## Decision contract

Hard release blockers are candidate class metrics below policy thresholds and material paired recall regressions. A paired regression requires both an adjusted p-value at or below alpha and a bootstrap interval entirely below `-regression_margin`. If no hard block exists but an interval crosses a class policy bar, the verdict is `NEEDS_EVIDENCE` and SegmentLens ranks targeted label requests. Its sample counts are prospective estimates conditional on the current observed rate remaining stable.

Class × segment findings are exploratory. They use BH FDR correction and are displayed in reports but do not block a release by themselves. This keeps discovery separate from hard operational decisions.

## Limitations

- Intervals assume the audit sample is representative; label noise limits every inference.
- McNemar requires paired predictions for the same stable example identifiers.
- Overlapping segments are dependent. BH is used for exploration; BY should be considered as a sensitivity analysis.
- Fault injection measures controlled detection power, not every kind of natural regression.
- Top-label calibration requires a confidence score; full multiclass calibration needs per-class probabilities.
- The targeted-evidence count is a prospective heuristic conditional on stable future performance, not a formal power/sample-size guarantee.
- SQLite is suitable for local/single-user history; use a managed transactional database for a multi-user deployment.
