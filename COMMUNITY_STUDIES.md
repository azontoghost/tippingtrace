# Built with `tippingtrace` — Certified Replication Registry

Welcome to the community replication registry for **`tippingtrace`**. Every study listed below links its published tables and figures to a deterministic `run_id`, typed Apache Parquet contract, and machine-auditable `manifest.json`.

## Certified Reference Studies

| Study / Benchmark | Domain | Engines Verified | Parity / Diagnostics | Run ID |
| :--- | :--- | :--- | :--- | :--- |
| **Synthetic Planted-Tipping & Spillover Benchmark** | Climate-Economy / Network IV | Python 3.10, R 4.5.2, Stata 17 MP | Max $|\Delta| < 10^{-14}$ across $\hat{\beta}$, CR1 SE, and Spatial-Network HAC SE | `517fcd391591aa84` |
| **Global Cereal Yield Tipping & Trade Spillovers (World Bank WDI, 1991–2022)** | Agricultural Macro / Climate | Python (`pytippingtrace`) | 37 countries, $N=1{,}168$, $\hat{\tau}=0.4832$, First-Stage $F=70.70$, Conservation residual $7.95 \times 10^{-14}$ | `518ec91390a6569d` |

## Add Your Replication Package

To register a published paper or working paper:
1. Run `python -m pytippingtrace.cli run-spec --spec examples/study_spec.yaml` (or your study YAML).
2. Attach your generated `tippingtrace_badge.svg` and `scorecard.html` to your replication repository.
3. Open a pull request adding a row to the table above with your paper title, DOI/URL, engines used, and `run_id`.
