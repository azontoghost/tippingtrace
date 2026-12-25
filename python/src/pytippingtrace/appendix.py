"""One-command LaTeX Online Appendix generator bundling tables, figures, and referee scorecard."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_online_appendix(
    out_dir: str | Path,
    summary_dict: dict[str, Any] | None = None,
    run_id: str = "",
) -> Path:
    """Generate a ready-to-compile LaTeX Online Appendix (online_appendix.tex)."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    app_path = dest / "online_appendix.tex"
    rid = run_id or str((summary_dict or {}).get("run_id", "unspecified"))

    fig_files = sorted((dest / "figures").glob("*.pdf")) if (dest / "figures").exists() else []
    fig_blocks = []
    for fpath in fig_files:
        rel = f"figures/{fpath.name}"
        title = fpath.stem.replace("_", " ").title()
        fig_blocks.append(
            "\\begin{figure}[htbp]\n"
            "  \\centering\n"
            f"  \\includegraphics[width=0.78\\textwidth]{{{rel}}}\n"
            f"  \\caption{{{title} (Run ID: \\texttt{{{rid}}}).}}\n"
            "\\end{figure}\n"
        )

    tab_files = sorted((dest / "tables").glob("*.tex")) if (dest / "tables").exists() else []
    tab_inputs = [f"\\input{{tables/{t.name}}}" for t in tab_files]

    tex = (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage[margin=0.95in]{geometry}\n"
        "\\usepackage{booktabs,graphicx,amsmath,amssymb}\n"
        "\\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue]{hyperref}\n"
        "\\title{Online Appendix: Automated Replication Diagnostics and Figures}\n"
        "\\author{Samuel Asumadu Sarkodie\\thanks{Corresponding Author. Independent Researcher. "
        "Email: \\href{mailto:asumadusarkodiesamuel@yahoo.com}{asumadusarkodiesamuel@yahoo.com}. "
        "ORCID: \\href{https://orcid.org/0000-0001-5035-5983}{https://orcid.org/0000-0001-5035-5983}.}}\n"
        "\\date{\\today}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        f"\\noindent\\textbf{{Provenance Run ID:}} \\texttt{{{rid}}}\\\\[1em]\n"
        "\\section{Estimation Tables}\n"
        + ("\n".join(tab_inputs) if tab_inputs else "No auxiliary tables exported.\n")
        + "\n\\section{Diagnostic Figure Gallery}\n"
        + ("\n".join(fig_blocks) if fig_blocks else "No figures exported.\n")
        + "\n\\end{document}\n"
    )
    app_path.write_text(tex, encoding="utf-8")
    return app_path
