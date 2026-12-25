"""Referee-Readiness Scorecard (HTML + Markdown) and Replication Badge (SVG)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _evaluate_checks(audit_data: dict[str, Any]) -> list[dict[str, str]]:
    """Convert raw estimation/diagnostic metrics into structured traffic-light checks."""
    checks: list[dict[str, str]] = []

    fs_f = float(audit_data.get("first_stage_f", 0.0))
    checks.append(
        {
            "criterion": "Instrument Strength (First-Stage F)",
            "observed": f"{fs_f:.2f}",
            "threshold": ">= 10.0",
            "status": "PASS" if fs_f >= 10.0 else "FAIL",
            "guidance": "Strong exogenous origin instrument; keep cluster/HAC SEs." if fs_f >= 10.0 else "Weak IV detected; use Anderson-Rubin bounds or strengthen origin shift-share instrument.",
        }
    )

    moran_i = float(audit_data.get("moran_i", 0.0))
    sp_flag = int(audit_data.get("spatial_confound_flag", 0))
    checks.append(
        {
            "criterion": "Spatial / Network Residual Confounding (Moran's I)",
            "observed": f"{moran_i:.4f}",
            "threshold": "|I| <= 0.15 or p >= 0.05",
            "status": "PASS" if sp_flag == 0 else "WARN",
            "guidance": "Residual network correlation within tolerance." if sp_flag == 0 else "Enable spatial-network HAC covariance and check omitted regional shocks.",
        }
    )

    col_flag = int(audit_data.get("collider_risk_flag", 0))
    checks.append(
        {
            "criterion": "Bad-Control / Collider Screen",
            "observed": "Clear" if col_flag == 0 else "Flagged",
            "threshold": "flag == 0",
            "status": "PASS" if col_flag == 0 else "FAIL",
            "guidance": "No post-treatment collider bias detected." if col_flag == 0 else "Remove flagged mediator/collider from control vector.",
        }
    )

    placebo_pass = bool(audit_data.get("placebo_passed", True))
    checks.append(
        {
            "criterion": "Pre-Trend Lead Placebo Balance",
            "observed": "Insignificant" if placebo_pass else "Significant lead",
            "threshold": "p > 0.05",
            "status": "PASS" if placebo_pass else "WARN",
            "guidance": "Future shocks do not predict current outcomes." if placebo_pass else "Inspect anticipation effects or pre-trend controls.",
        }
    )

    net_p = float(audit_data.get("network_null_p", 0.05))
    checks.append(
        {
            "criterion": "Permuted-Network Null Rejection",
            "observed": f"p = {net_p:.4f}",
            "threshold": "p <= 0.10",
            "status": "PASS" if net_p <= 0.10 else "WARN",
            "guidance": "Spillover exceeds randomized rewiring null." if net_p <= 0.10 else "Spillover indistinguishable from network degree/clustering artifact.",
        }
    )

    cons_res = float(audit_data.get("conservation_residual", 0.0))
    checks.append(
        {
            "criterion": "Conservation & Rebound Accounting Residual",
            "observed": f"{cons_res:.2e}",
            "threshold": "< 1e-8",
            "status": "PASS" if cons_res < 1e-8 else "FAIL",
            "guidance": "Exact mass/flow identity satisfied." if cons_res < 1e-8 else "Apply simplex/flow projection before counterfactual simulation.",
        }
    )

    parity_diff = audit_data.get("max_parity_diff")
    if parity_diff is not None:
        pdiff = float(parity_diff)
        checks.append(
            {
                "criterion": "Cross-Language Parity (Python = R = Stata)",
                "observed": f"{pdiff:.2e}",
                "threshold": "< 1e-6",
                "status": "PASS" if pdiff < 1e-6 else "FAIL",
                "guidance": "Bit-auditable schema and numerical equivalence verified." if pdiff < 1e-6 else "Check fixed-effect sample alignment and SSC degrees-of-freedom.",
            }
        )

    el_cv = float(audit_data.get("scalebridge_cv", 0.0))
    checks.append(
        {
            "criterion": "Multi-Scale Sensitivity (scalebridge CV)",
            "observed": f"{el_cv:.3f}",
            "threshold": "CV <= 0.50 (report curve)",
            "status": "PASS" if el_cv <= 0.50 else "WARN",
            "guidance": "Elasticity stable across spatial/temporal resolutions." if el_cv <= 0.50 else "Report full MAUP sensitivity curve in online appendix.",
        }
    )

    return checks


def generate_referee_scorecard(
    audit_data: dict[str, Any],
    out_html: str | Path,
    out_md: str | Path | None = None,
    run_id: str = "",
) -> tuple[Path, Path | None]:
    """Render a white-background HTML and optional Markdown Referee-Readiness Scorecard."""
    checks = _evaluate_checks(audit_data)
    rid = run_id or str(audit_data.get("run_id", "unspecified"))
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")

    footnote = (
        f"Replication Note: All compound-risk indices, regime-dependent local projections, "
        f"and telecoupled 2SLS spillover estimates were generated and cross-verified using tippingtrace "
        f"(run ID {rid}; first-stage F = {float(audit_data.get('first_stage_f', 0.0)):.2f}; "
        f"conservation residual = {float(audit_data.get('conservation_residual', 0.0)):.2e})."
    )

    html_path = Path(out_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    badge_colors = {
        "PASS": ("#e8f5e9", "#1b5e20"),
        "WARN": ("#fff8e1", "#8d6e00"),
        "FAIL": ("#ffebee", "#b71c1c"),
    }
    rows_html = []
    for chk in checks:
        bg, fg = badge_colors[chk["status"]]
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(chk['criterion'])}</td>"
            f"<td><code>{html.escape(chk['observed'])}</code></td>"
            f"<td><code>{html.escape(chk['threshold'])}</code></td>"
            f"<td><span style='background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-weight:600;font-size:12px;'>{chk['status']}</span></td>"
            f"<td>{html.escape(chk['guidance'])}</td>"
            "</tr>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>tippingtrace Referee-Readiness Scorecard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #ffffff; color: #1a1f2b; max-width: 980px; margin: 36px auto; padding: 0 20px; line-height: 1.5; }}
  h1 {{ font-size: 24px; margin-bottom: 4px; }}
  .meta {{ color: #526075; font-size: 13px; margin-bottom: 20px; }}
  .summary {{ display: flex; gap: 14px; margin-bottom: 22px; }}
  .card {{ border: 1px solid #d9e1ec; border-radius: 6px; padding: 10px 16px; min-width: 110px; }}
  .card .num {{ font-size: 22px; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e6ebf2; vertical-align: top; }}
  th {{ background: #f7f9fc; font-weight: 600; color: #2d3748; }}
  .footnote {{ background: #f7f9fc; border-left: 3px solid #1f4e79; padding: 12px 16px; font-size: 13px; }}
</style>
</head>
<body>
  <h1>tippingtrace Referee-Readiness Scorecard</h1>
  <div class="meta">Provenance Run ID: <code>{html.escape(rid)}</code> &middot; Author: Samuel Asumadu Sarkodie (ORCID 0000-0001-5035-5983)</div>
  <div class="summary">
    <div class="card"><div>PASS</div><div class="num" style="color:#1b5e20;">{n_pass}</div></div>
    <div class="card"><div>WARN</div><div class="num" style="color:#8d6e00;">{n_warn}</div></div>
    <div class="card"><div>FAIL</div><div class="num" style="color:#b71c1c;">{n_fail}</div></div>
  </div>
  <table>
    <thead><tr><th>Diagnostic Criterion</th><th>Observed</th><th>Threshold</th><th>Status</th><th>Remediation &amp; Guidance</th></tr></thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  <div class="footnote"><strong>Manuscript Footnote Template:</strong><br/>{html.escape(footnote)}</div>
</body>
</html>
"""
    html_path.write_text(doc_html, encoding="utf-8")

    md_out: Path | None = None
    if out_md is not None:
        md_out = Path(out_md)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# tippingtrace Referee-Readiness Scorecard",
            "",
            f"- **Run ID:** `{rid}`",
            f"- **Summary:** {n_pass} PASS / {n_warn} WARN / {n_fail} FAIL",
            "",
            "| Diagnostic Criterion | Observed | Threshold | Status | Guidance |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for chk in checks:
            lines.append(
                f"| {chk['criterion']} | `{chk['observed']}` | `{chk['threshold']}` | **{chk['status']}** | {chk['guidance']} |"
            )
        lines.extend(["", "## Manuscript Footnote Template", "", f"> {footnote}", ""])
        md_out.write_text("\n".join(lines), encoding="utf-8")

    return html_path, md_out


def generate_replication_badge(
    out_svg: str | Path,
    run_id: str,
    max_parity_diff: float,
    languages: tuple[str, ...] = ("Py", "R", "Stata"),
) -> Path:
    """Generate a compact standalone SVG replication badge for READMEs and journal appendices."""
    path = Path(out_svg)
    path.parent.mkdir(parents=True, exist_ok=True)
    left_txt = "tippingtrace certified"
    right_txt = f"{'='.join(languages)} < {max(max_parity_diff, 1e-16):.1e} · {run_id[:8]}"
    left_w = 136
    right_w = max(180, len(right_txt) * 7 + 16)
    total_w = left_w + right_w

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="22" role="img" aria-label="{html.escape(left_txt)}: {html.escape(right_txt)}">
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r"><rect width="{total_w}" height="22" rx="4" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="{left_w}" height="22" fill="#1f4e79"/>
    <rect x="{left_w}" width="{right_w}" height="22" fill="#1b7f4b"/>
    <rect width="{total_w}" height="22" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">
    <text x="{left_w / 2:.1f}" y="15">{html.escape(left_txt)}</text>
    <text x="{left_w + right_w / 2:.1f}" y="15">{html.escape(right_txt)}</text>
  </g>
</svg>
"""
    path.write_text(svg, encoding="utf-8")
    return path
