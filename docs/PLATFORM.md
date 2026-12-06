# Platform architecture

SegmentLens has three deliberately separate responsibilities:

1. **Model runner** (`segmentlens.runner`): trains only approved scikit-learn model families and emits a paired held-out prediction CSV. It supports logistic regression, random forest, and histogram gradient boosting.
2. **Audit engine** (`segmentlens.audit`): remains model-agnostic. It only consumes paired predictions and a policy, so externally generated predictions can be audited without training inside this project.
3. **FastAPI adapter** (`segmentlens.api`): validates JSON/CSV requests, invokes the audit engine, persists an audit event, and returns a structured result.

## API contract

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/audits?limit=20` | Recent immutable audit events |
| `POST` | `/audits` | Audit validated JSON prediction rows; accepts an optional policy object |
| `POST` | `/audits/upload` | Audit a CSV upload up to 20 MiB using the default policy |

When running locally, FastAPI generates interactive documentation at `/docs`.

## Security boundary

The API accepts prediction data, not `joblib`, `pickle`, or arbitrary model code. The model runner only creates named, built-in estimators. If deployed publicly, add authentication, rate limits, TLS, a managed database, file malware scanning, monitoring, backups, and a reverse proxy before treating it as production-ready.

## CI semantics

The command-line exit status is now:

- `0`: `PASS`
- `1`: `FAIL` **or** `NEEDS_EVIDENCE` — do not deploy automatically
- `2`: invalid input/configuration/runtime validation error

`NEEDS_EVIDENCE` is a deliberate safe-stop, not a successful gate result.
