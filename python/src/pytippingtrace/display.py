"""Rich Jupyter/Quarto HTML diagnostic card wrapper (100% dict-compatible)."""

from __future__ import annotations

import html
from typing import Any


class TippingTraceResult(dict):
    """Dictionary subclass providing rich white-background _repr_html_() cards in notebooks."""

    def _repr_html_(self) -> str:
        title = html.escape(str(self.get("_display_title", "tippingtrace Estimation Summary")))
        fs_f = self.get("first_stage_f")
        weak = self.get("weak_iv_flag")
        moran = self.get("moran_i")
        sp_flag = self.get("spatial_confound_flag")
        col_flag = self.get("collider_risk_flag")
        ar = self.get("anderson_rubin")

        badges = []
        if fs_f is not None:
            ok = int(weak or 0) == 0
            bg, fg = ("#e8f5e9", "#1b5e20") if ok else ("#ffebee", "#b71c1c")
            badges.append(
                f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-weight:600;font-size:12px;'>"
                f"First-Stage F = {float(fs_f):.2f} ({'PASS' if ok else 'WEAK IV'})</span>"
            )
        if moran is not None:
            ok = int(sp_flag or 0) == 0
            bg, fg = ("#e8f5e9", "#1b5e20") if ok else ("#fff8e1", "#8d6e00")
            badges.append(
                f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-weight:600;font-size:12px;'>"
                f"Moran's I = {float(moran):.4f} ({'PASS' if ok else 'WARN'})</span>"
            )
        if col_flag is not None:
            ok = int(col_flag) == 0
            bg, fg = ("#e8f5e9", "#1b5e20") if ok else ("#ffebee", "#b71c1c")
            badges.append(
                f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-weight:600;font-size:12px;'>"
                f"Collider Screen: {'CLEAR' if ok else 'FLAGGED'}</span>"
            )
        if isinstance(ar, dict):
            ci_str = (
                f"[{ar['ar_ci_low']:.3f}, {ar['ar_ci_high']:.3f}]"
                if ar.get("ar_bounded")
                else "Unbounded"
            )
            badges.append(
                f"<span style='background:#eff6ff;color:#1f4e79;padding:2px 8px;border-radius:4px;font-weight:600;font-size:12px;'>"
                f"Anderson-Rubin 95% CI: {html.escape(ci_str)}</span>"
            )

        table_html = ""
        coef_df = self.get("coef_diagnostics")
        if hasattr(coef_df, "iterrows"):
            rows = []
            for _, r in coef_df.iterrows():
                rows.append(
                    "<tr>"
                    f"<td style='padding:6px 10px;border-bottom:1px solid #e6ebf2;'><code>{html.escape(str(r.get('term', '')))}</code></td>"
                    f"<td style='padding:6px 10px;border-bottom:1px solid #e6ebf2;text-align:right;'>{float(r.get('estimate', 0.0)):.4f}</td>"
                    f"<td style='padding:6px 10px;border-bottom:1px solid #e6ebf2;text-align:right;'>{float(r.get('se', 0.0)):.4f}</td>"
                    f"<td style='padding:6px 10px;border-bottom:1px solid #e6ebf2;text-align:right;'>{float(r.get('p_value', 1.0)):.4f}</td>"
                    "</tr>"
                )
            table_html = (
                "<table style='width:100%;border-collapse:collapse;font-size:13px;margin-top:8px;'>"
                "<thead><tr style='background:#f7f9fc;'>"
                "<th style='padding:6px 10px;text-align:left;'>Term</th>"
                "<th style='padding:6px 10px;text-align:right;'>Estimate</th>"
                "<th style='padding:6px 10px;text-align:right;'>SE</th>"
                "<th style='padding:6px 10px;text-align:right;'>p-value</th>"
                "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
            )

        return (
            "<div style='font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;"
            "background:#ffffff;color:#1a1f2b;border:1px solid #d9e1ec;border-radius:8px;padding:14px 16px;max-width:740px;'>"
            f"<div style='font-weight:700;font-size:15px;margin-bottom:8px;color:#1f4e79;'>{title}</div>"
            f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px;'>{''.join(badges)}</div>"
            f"{table_html}</div>"
        )
