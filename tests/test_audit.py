from segmentlens.audit import run_audit
from segmentlens.cli import main
from segmentlens.experiments import run_power_experiment
from segmentlens.models import Prediction
from segmentlens.policy import Policy
from segmentlens.report import write_html, write_json
from segmentlens.storage import AuditStore


def predictions() -> list[Prediction]:
    rows = []
    for index in range(50):
        rows.append(Prediction(str(index), "refund", "refund", "refund", "email", 0.9))
    for index in range(50, 100):
        rows.append(Prediction(str(index), "billing", "billing", "billing", "web", 0.9))
    return rows


def test_clean_paired_audit_passes() -> None:
    policy = Policy(min_support=20, bootstrap_samples=100)
    result = run_audit(predictions(), policy)
    assert result.verdict == "PASS"
    assert result.balanced_accuracy == 1.0
    assert result.mode == "comparative"


def test_standalone_audit_needs_no_baseline_prediction() -> None:
    rows = [Prediction("1", "yes", None, "yes"), Prediction("2", "no", None, "no")]
    result = run_audit(rows, Policy(min_support=1, bootstrap_samples=100))
    assert result.mode == "standalone"
    assert result.comparisons == ()
    assert result.verdict == "NEEDS_EVIDENCE"


def test_mixed_comparative_and_standalone_rows_are_rejected() -> None:
    rows = [Prediction("1", "yes", "yes", "yes"), Prediction("2", "no", None, "no")]
    try:
        run_audit(rows, Policy(min_support=1, bootstrap_samples=100))
    except ValueError as error:
        assert "every row" in str(error)
    else:
        raise AssertionError("mixed audit modes must fail")


def test_critical_class_blocks_even_when_one_finding_is_allowed() -> None:
    rows = [Prediction(str(index), "refund", "refund", "billing") for index in range(30)]
    result = run_audit(rows, Policy(min_support=30, max_blocking_findings=1,
                                    critical_classes=("refund",), bootstrap_samples=100))
    assert result.verdict == "FAIL"


def test_slice_analysis_uses_the_class_specific_recall_bar() -> None:
    rows = [Prediction(str(index), "refund", None, "billing", "email") for index in range(30)]
    policy = Policy(min_support=30, min_recall=0.8,
                    class_thresholds={"refund": {"min_recall": 0.0}}, bootstrap_samples=100)
    result = run_audit(rows, policy)
    refund_slice = next(item for item in result.slices if item.label == "refund")
    assert refund_slice.decision == "OK"


def test_duplicate_identifiers_are_rejected() -> None:
    rows = predictions()
    rows.append(rows[0])
    try:
        run_audit(rows, Policy(bootstrap_samples=100))
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("duplicate ids must fail")


def test_reports_include_verdict_and_lineage(tmp_path) -> None:
    result = run_audit(predictions(), Policy(min_support=20, bootstrap_samples=100))
    json_path = tmp_path / "audit.json"
    html_path = tmp_path / "audit.html"
    write_json(result, json_path)
    write_html(result, html_path)
    assert '"verdict": "PASS"' in json_path.read_text(encoding="utf-8")
    assert "Canonical SHA-256" in html_path.read_text(encoding="utf-8")


def test_audit_store_preserves_each_same_lineage_event(tmp_path) -> None:
    result = run_audit(predictions(), Policy(min_support=20, bootstrap_samples=100))
    store = AuditStore(tmp_path / "history.sqlite")
    assert store.save(result) != store.save(result)
    assert len(store.recent()) == 2


def test_class_thresholds_override_the_default_policy() -> None:
    policy = Policy(min_recall=0.9, class_thresholds={"refund": {"min_recall": 0.1}}, bootstrap_samples=100)
    assert policy.thresholds_for("refund") == (0.1, 0.7, 0.75)
    assert policy.thresholds_for("billing") == (0.9, 0.7, 0.75)


def test_power_experiment_reports_a_rate_interval() -> None:
    rows = predictions()
    values = run_power_experiment(rows, Policy(min_recall=0, min_precision=0, min_f1=0, min_support=10,
                                                bootstrap_samples=100), "refund", [30], [0.0], repetitions=2,
                                  bootstrap_samples=100)
    assert len(values) == 1
    assert 0 <= values[0].rate_ci.lower <= values[0].rate <= values[0].rate_ci.upper <= 1


def test_uncertain_metrics_return_a_targeted_evidence_plan() -> None:
    rows = []
    for label, other in (("refund", "billing"), ("billing", "refund")):
        for index in range(30):
            prediction = label if index < 24 else other
            rows.append(Prediction(f"{label}-{index}", label, prediction, prediction))
    result = run_audit(rows, Policy(min_support=30, bootstrap_samples=100))
    assert result.verdict == "NEEDS_EVIDENCE"
    assert {item.label for item in result.evidence_plan} == {"billing", "refund"}
    assert all(item.additional_examples > 0 for item in result.evidence_plan)


def test_bootstrap_tolerates_a_resample_without_one_class() -> None:
    rows = [Prediction("1", "yes", "yes", "yes"), Prediction("2", "no", "no", "no")]
    result = run_audit(rows, Policy(min_support=1, bootstrap_samples=100))
    assert 0 <= result.macro_f1_ci.lower <= result.macro_f1_ci.upper <= 1


def test_cli_blocks_ci_when_evidence_is_inconclusive(tmp_path) -> None:
    input_path = tmp_path / "predictions.csv"
    input_path.write_text(
        "id,y_true,baseline_prediction,candidate_prediction\n1,yes,yes,yes\n2,no,no,no\n",
        encoding="utf-8",
    )
    policy_path = tmp_path / "policy.json"
    policy_path.write_text('{"min_support": 1, "bootstrap_samples": 100}', encoding="utf-8")
    code = main([str(input_path), "--policy", str(policy_path), "--no-store",
                 "--json-out", str(tmp_path / "audit.json"), "--html-out", str(tmp_path / "audit.html")])
    assert code == 1
