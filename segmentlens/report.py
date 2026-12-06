from __future__ import annotations

import html
import json
from dataclasses import asdict
from pathlib import Path

from .audit import AuditResult


def write_json(result: AuditResult, path: Path) -> None:
    path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")


def write_html(result: AuditResult, path: Path) -> None:
    def text(value: object) -> str:
        return html.escape(str(value))

    metric_rows = "".join(
        f"<tr><td>{text(m.label)}</td><td>{m.support}</td><td>{m.precision:.3f} "
        f"[{m.precision_ci.lower:.3f}, {m.precision_ci.upper:.3f}]</td><td>{m.recall:.3f} "
        f"[{m.recall_ci.lower:.3f}, {m.recall_ci.upper:.3f}]</td><td>{m.f1:.3f}</td></tr>"
        for m in result.candidate_metrics
    )
    comparison_rows = "".join(
        f"<tr><td>{text(c.label)}</td><td>{c.support}</td><td>{c.baseline_recall:.3f}</td>"
        f"<td>{c.candidate_recall:.3f}</td><td>{c.recall_delta:.3f} "
        f"[{c.delta_ci.lower:.3f}, {c.delta_ci.upper:.3f}]</td><td>{c.raw_p_value:.4g}</td>"
        f"<td>{c.adjusted_p_value:.4g}</td><td>{text(c.decision)}</td></tr>"
        for c in result.comparisons
    ) or "<tr><td colspan='8'>Comparative analysis was not requested for this standalone audit.</td></tr>"
    slice_rows = "".join(
        f"<tr><td>{text(s.label)}</td><td>{text(s.segment)}</td><td>{s.support}</td>"
        f"<td>{s.candidate_recall:.3f} [{s.recall_ci.lower:.3f}, {s.recall_ci.upper:.3f}]</td>"
        f"<td>{s.raw_p_value:.4g}</td><td>{s.adjusted_p_value:.4g}</td><td>{text(s.decision)}</td></tr>"
        for s in result.slices
    ) or "<tr><td colspan='7'>No slices met minimum support.</td></tr>"
    blockers = "".join(f"<li>{text(reason)}</li>" for reason in result.blocking_reasons) or "<li>None</li>"
    evidence_rows = "".join(
        f"<tr><td>{text(item.label)}</td><td>{text(item.metric)}</td><td>{item.current_support}</td>"
        f"<td>{item.estimate:.3f} [{item.interval.lower:.3f}, {item.interval.upper:.3f}]</td>"
        f"<td>{item.threshold:.3f}</td><td>{item.additional_examples:,}</td><td>{text(item.rationale)}</td></tr>"
        for item in result.evidence_plan
    ) or "<tr><td colspan='7'>No targeted evidence is needed.</td></tr>"
    calibration_svg = _calibration_svg(result)
    colour = {"FAIL": "#a61b1b", "NEEDS_EVIDENCE": "#9a6700", "PASS": "#0c6b3a"}[result.verdict]
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>SegmentLens audit</title>
<style>body{{font-family:system-ui;margin:2rem;color:#18212f}} table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #cbd5e1;padding:.45rem;text-align:left}}th{{background:#edf2f7}}.verdict{{padding:1rem;color:white;background:{colour};font-size:1.5rem;font-weight:700}}</style></head><body>
<h1>SegmentLens release-gate audit</h1><div class='verdict'>{text(result.verdict)}</div>
<p>Mode: {text(result.mode)} · App {text(result.app_version)} · Policy {text(result.policy_version)} · Policy SHA-256 {text(result.policy_hash)} · Dataset SHA-256 {text(result.dataset_hash)} · Canonical SHA-256 {text(result.canonical_hash)}</p>
<h2>Blocking reasons</h2><ul>{blockers}</ul>
<h2>Targeted evidence plan</h2><p>Additional examples are prospective estimates assuming the current rate persists; they are not a guarantee of eventual approval.</p><table><tr><th>Class</th><th>Metric</th><th>Current support</th><th>Estimate (95% Wilson)</th><th>Policy bar</th><th>Estimated additional labels</th><th>Reason</th></tr>{evidence_rows}</table>
<h2>Candidate class metrics</h2><table><tr><th>Class</th><th>Support</th><th>Precision (95% Wilson)</th><th>Recall (95% Wilson)</th><th>F1</th></tr>{metric_rows}</table>
<h2>Paired baseline comparison</h2><table><tr><th>Class</th><th>Support</th><th>Baseline recall</th><th>Candidate recall</th><th>Delta (bootstrap 95% CI)</th><th>Raw p</th><th>Adjusted p</th><th>Decision</th></tr>{comparison_rows}</table>
<h2>Exploratory class × segment findings (BH FDR controlled)</h2><table><tr><th>Class</th><th>Segment</th><th>Support</th><th>Candidate recall (95% Wilson)</th><th>Raw p</th><th>BH p</th><th>Decision</th></tr>{slice_rows}</table>
<h2>Overall</h2><p>Macro F1: {result.macro_f1:.3f} [{result.macro_f1_ci.lower:.3f}, {result.macro_f1_ci.upper:.3f}] · Weighted F1: {result.weighted_f1:.3f} · Balanced accuracy: {result.balanced_accuracy:.3f} · MCC: {result.mcc:.3f} · ECE: {result.ece if result.ece is not None else 'not supplied'} · Top-label Brier: {result.brier_score if result.brier_score is not None else 'not supplied'}</p>
<h2>Confidence calibration</h2>{calibration_svg}
<p><small>Intervals express sampling uncertainty. Slice findings are exploratory and use false-discovery-rate control; they do not independently block this release.</small></p></body></html>"""
    path.write_text(page, encoding="utf-8")


def _calibration_svg(result: AuditResult) -> str:
    if not result.calibration_bins:
        return "<p>No candidate confidence values were supplied.</p>"
    width, height, pad = 520, 300, 42
    plot_width, plot_height = width - 2 * pad, height - 2 * pad
    points = " ".join(f"{pad + item.mean_confidence * plot_width:.1f},{height - pad - item.accuracy * plot_height:.1f}"
                      for item in result.calibration_bins)
    circles = "".join(f"<circle cx='{pad + item.mean_confidence * plot_width:.1f}' cy='{height - pad - item.accuracy * plot_height:.1f}' r='5'><title>n={item.count}, confidence={item.mean_confidence:.3f}, accuracy={item.accuracy:.3f}</title></circle>"
                      for item in result.calibration_bins)
    return (f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='Reliability diagram' style='max-width:520px;width:100%;background:#fff;border:1px solid #cbd5e1'>"
            f"<line x1='{pad}' y1='{height-pad}' x2='{width-pad}' y2='{pad}' stroke='#94a3b8' stroke-dasharray='5 4'/><line x1='{pad}' y1='{height-pad}' x2='{width-pad}' y2='{height-pad}' stroke='#334155'/><line x1='{pad}' y1='{height-pad}' x2='{pad}' y2='{pad}' stroke='#334155'/><polyline points='{points}' fill='none' stroke='#2563eb' stroke-width='2'/>{circles}<text x='{width/2}' y='{height-8}' text-anchor='middle'>Mean confidence</text><text x='15' y='{height/2}' text-anchor='middle' transform='rotate(-90 15 {height/2})'>Observed accuracy</text></svg>")
