# SegmentLens2

SegmentLens2 is a statistically controlled quality gate for single-label classification models. It supports **standalone evaluation** of one candidate model against absolute policy requirements and **comparative audits** that compare a candidate with a baseline on the same evaluation examples.

## What it does

- Computes per-class precision, recall, F1 and Wilson confidence intervals.
- Reports macro/weighted F1, macro recall (balanced accuracy), MCC and optional confidence calibration error.
- Tests paired candidate regressions with exact McNemar tests and paired-bootstrap recall-difference intervals.
- Corrects paired class tests using Holm, BH, or BY; explores class × segment findings under BH FDR control.
- Uses a validated, versioned policy file rather than hard-coded thresholds.
- Supports per-class metric bars and critical classes, which block a release even when the policy allows a limited number of non-critical findings.
- Records raw dataset and canonical-data SHA-256 hashes in JSON and HTML reports.
- Returns CI exit codes: `0` pass, `1` release gate failed, `2` invalid input or configuration.
- Returns `NEEDS_EVIDENCE` with a ranked targeted-label plan when metrics are inconclusive rather than pretending a small sample is a pass.

## LIVE DEMO
https://segmentlens2.streamlit.app/

## Input CSV

Required columns are `id`, `y_true`, and `candidate_prediction`. Add `baseline_prediction` to enable comparative regression analysis. Optional columns are `segment` and `candidate_confidence` (a value from 0 to 1).

```csv
id,y_true,baseline_prediction,candidate_prediction,segment,candidate_confidence
1,refund,refund,refund,email,0.94
2,billing,billing,refund,web,0.77
```

For standalone evaluation, omit `baseline_prediction`:

```csv
id,y_true,candidate_prediction,segment,candidate_confidence
1,refund,refund,email,0.94
```

## Run

```bash
python -m pip install -e .
segmentlens predictions.csv --policy policy.example.json \
  --json-out audit.json --html-out audit.html
```

## Scope discipline

The core is a defensible statistical release gate with a local API and approved-model runner. Root-cause ML, cost analysis, memo generation, What-If forecasting, authentication, and Kubernetes are deliberately deferred. Diagnostic output is evidence-based (support, intervals, and comparisons), rather than claiming unvalidated causal root causes.

## Evaluation

`segmentlens.experiments` contains deterministic fault injection for measuring detection power and clean-run false-alarm rates. Fault injection alters candidate predictions only; it never changes labels or the baseline. It measures controlled sensitivity, not natural-regression performance, so a real model-version case study remains important.

## Real-life dataset demonstration

The included real-data path uses UCI Bank Marketing, not synthetic records. It trains a baseline and candidate model on actual campaign data, uses a chronological holdout, and audits their paired held-out predictions. See [the dataset protocol](docs/DATASET.md), then run:

```bash
python -m pip install -e '.[real-data]'
python scripts/run_bank_marketing.py
segmentlens data/paired_bank_marketing.csv --policy policy.example.json
```

Measure clean-run false alarms and fault-detection power on repeated samples of that real held-out data:

```bash
python scripts/run_power_experiment.py data/paired_bank_marketing.csv --repetitions 100
```

The experiment's default policy isolates paired-regression detection; it is not the policy used for a production-quality release decision.

## Development

```bash
python -m pip install pytest ruff
pytest -q
ruff check .
```

The included tests cover Wilson intervals, exact McNemar behaviour, Holm/BH adjustments, deterministic clean audits, and duplicate-ID rejection. Expand these with property tests and simulation coverage tests before claiming empirical error-rate guarantees.

## Optional review dashboard

```bash
python -m pip install -e '.[ui,real-data]'
streamlit run app.py
```

The dashboard is for local analyst review. CI should use the deterministic CLI and its exit code.

## Platform API and model runner

SegmentLens keeps three responsibilities separate: the controlled model runner creates paired predictions, the audit engine evaluates them, and the FastAPI service exposes audits to other tools. It never accepts arbitrary serialized model files.

```bash
python -m pip install -e '.[api,real-data]'
python scripts/train_models.py labelled.csv --target outcome --segment-column channel \
  --baseline logistic_regression --candidate random_forest
uvicorn segmentlens.api:app --reload
```

The API then serves `GET /health`, `POST /audits` (validated JSON), `POST /audits/upload` (CSV up to 20 MiB), and `GET /audits`. Interactive documentation is available at `/docs` while running locally.

For a containerized local API:

```bash
docker build -t segmentlens .
docker run --rm -p 8000:8000 -v "$(pwd)/runtime:/app/runtime" segmentlens
```

The image runs as an unprivileged user. Add authentication, TLS termination, a managed database, backups, and rate limiting before exposing it publicly.
