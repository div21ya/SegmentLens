"""Local Streamlit review dashboard for audits and controlled model comparison."""
import tempfile
from pathlib import Path

import streamlit as st

from segmentlens.audit import run_audit
from segmentlens.io import read_predictions
from segmentlens.policy import Policy
from segmentlens.report import write_html
from segmentlens.runner import SUPPORTED_MODELS, train_and_export

st.set_page_config(page_title="SegmentLens", layout="wide")
st.title("SegmentLens release-gating platform")
st.caption("Train approved models or audit existing paired predictions using the same statistical release gate.")

mode = st.radio("Workflow", ["Audit paired predictions", "Train and compare approved models"], horizontal=True)
policy_upload = st.file_uploader("Optional versioned policy JSON", type="json")
upload = st.file_uploader("CSV input", type="csv")
if upload is None:
    st.info("Upload a standalone or paired-predictions CSV, or a labelled CSV to train controlled model comparisons.")
    st.stop()

with tempfile.TemporaryDirectory() as directory:
    directory_path = Path(directory)
    input_path = directory_path / "input.csv"
    input_path.write_bytes(upload.getvalue())
    try:
        if policy_upload is None:
            policy = Policy()
        else:
            policy_path = directory_path / "policy.json"
            policy_path.write_bytes(policy_upload.getvalue())
            policy = Policy.from_json(policy_path)

        if mode == "Audit paired predictions":
            predictions, raw = read_predictions(input_path)
        else:
            import pandas as pd

            columns = list(pd.read_csv(input_path, nrows=2).columns)
            target = st.selectbox("Target column", columns)
            id_column = st.selectbox("Optional unique ID column", ["(generate IDs)", *columns])
            segment_column = st.selectbox("Optional segment column", ["(none)", *columns])
            baseline = st.selectbox("Baseline model", sorted(SUPPORTED_MODELS), index=0)
            candidate = st.selectbox("Candidate model", sorted(SUPPORTED_MODELS), index=1)
            if st.button("Train models and run audit", type="primary"):
                paired_path = directory_path / "paired.csv"
                train_and_export(input_path, paired_path, target, baseline, candidate,
                                 None if id_column == "(generate IDs)" else id_column,
                                 None if segment_column == "(none)" else segment_column)
                predictions, raw = read_predictions(paired_path)
            else:
                st.info("Choose configuration, then select “Train models and run audit”.")
                st.stop()
        result = run_audit(predictions, policy, raw)
    except (ValueError, KeyError) as error:
        st.error(str(error))
        st.stop()

    st.metric("Release verdict", result.verdict)
    st.caption(f"{result.mode.title()} audit · Policy {result.policy_version} · Dataset {result.dataset_hash[:12]}…")
    if result.blocking_reasons:
        st.error("\n".join(f"• {reason}" for reason in result.blocking_reasons))
    if result.evidence_plan:
        st.warning("Release evidence is inconclusive. Prioritise the following labels before deciding.")
        st.dataframe([{"class": item.label, "metric": item.metric, "current_support": item.current_support,
                       "policy_bar": item.threshold, "estimated_additional_labels": item.additional_examples,
                       "reason": item.rationale} for item in result.evidence_plan], use_container_width=True)

    st.subheader("Candidate class metrics")
    st.dataframe([{"class": item.label, "support": item.support, "precision": item.precision,
                   "recall": item.recall, "f1": item.f1, "recall_low": item.recall_ci.lower,
                   "recall_high": item.recall_ci.upper} for item in result.candidate_metrics], use_container_width=True)
    st.subheader("Paired model comparison")
    st.dataframe([{"class": item.label, "delta_recall": item.recall_delta, "delta_low": item.delta_ci.lower,
                   "delta_high": item.delta_ci.upper, "adjusted_p": item.adjusted_p_value,
                   "decision": item.decision} for item in result.comparisons], use_container_width=True)
    st.subheader("Calibration")
    st.line_chart({"observed_accuracy": {item.mean_confidence: item.accuracy for item in result.calibration_bins}})

    html_path = directory_path / "audit.html"
    write_html(result, html_path)
    st.download_button("Download HTML report", html_path.read_bytes(), "segmentlens-audit.html", "text/html")
