# `tippingtrace`

**Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics across Python, R, and Stata**

`tippingtrace` is a polyglot open-source package suite (`pytippingtrace`, `rtippingtrace`, and `tippingtrace` in Stata) linked via a typed Apache Parquet contract (`schemas/contract.json`, schema version `1.0.0`) with an automatic schema-validated Stata binary bridge and a machine-auditable provenance ledger (`manifest.json`).

## Author & Attribution

- **Author:** Samuel Asumadu Sarkodie (Corresponding Author)
- **Affiliation:** El99Link Research and Technologies LTD, Kumasi, Ghana
- **Email:** [asumadusarkodiesamuel@yahoo.com](mailto:asumadusarkodiesamuel@yahoo.com)
- **ORCID:** [https://orcid.org/0000-0001-5035-5983](https://orcid.org/0000-0001-5035-5983)
- **License:** MIT

## Architecture Overview

| Layer | Package | Core Capabilities | Contract Artifact |
| :--- | :--- | :--- | :--- |
| **1. Ingestion, Compound Risk, EWS & Multi-Scale** | `pytippingtrace` (Python) | Gridded/panel alignment, copula tail-risk & compound indices, pre-tipping EWS fragility (`rolling_ar1`, `rolling_var`, flickering, spectral ratio), multi-resolution `scalebridge`, sparse network weights | `panel_compound.parquet`, `weights_sparse.parquet` |
| **2. Causal Tipping, Telecoupling & Distributional** | `tippingtrace` (Stata), `rtippingtrace` (R), `pytippingtrace` (Python) | State-dependent Local Projections (sharp & logistic), threshold/hysteresis tests, fragility × shock interaction, spillover 2SLS IV + weak-IV/Moran/collider flags, dual-ledger rebound decomposition, quantile/strata & corridor exceedance | `irf_regimes.parquet`, `coef_diagnostics.parquet` |
| **3. Conservation, Falsification & Synthesis** | `pytippingtrace` & `rtippingtrace` | Simplex/flow/transition conservation guardrails, counterfactual IRF simulation, lead placebo, network permutation & spatial surrogate nulls, LaTeX tables, publication figures, SHA-256 `manifest.json` | `outputs/tables/*.tex`, `outputs/figures/*.pdf`, `manifest.json` |

## Numerical Parity & SSC Specification

All three implementations share exact mathematical specifications:
1. **Two-Way Fixed Effects:** Alternating projections (Frisch-Waugh-Lovell) demeaning at `1e-12` tolerance over `unit_id` and `time_id`.
2. **Clustered & Spatial-Network HAC VCOV:** Unit-clustered CR1 (`(G/(G-1)) * ((N-1)/(N-K_eff))`), Cameron-Gelbach-Miller two-way clustering with PSD eigenvalue floor, and Bartlett + symmetric network adjacency HAC (`K_S = I + rho * W_sym + rho^2 * W_sym^2`).
3. **2SLS Spillover IV:** Exact two-stage least squares with first-stage F-statistic (`weak_iv_flag` when `F < 10`), residual network autocorrelation (`spatial_confound_flag`), and collider correlation screening (`collider_risk_flag`).

## Quickstart

### Python (`pytippingtrace`)
```powershell
cd python
pip install -e .
pytest tests -v
```

### R (`rtippingtrace`)
```powershell
R CMD INSTALL --no-multiarch -l .r_lib r
Rscript r/tests/run_tests.R
```

### Stata (`tippingtrace`)
Add `stata/ado` and `stata/help` to your `adopath`, then run:
```stata
adopath ++ "stata/ado"
adopath ++ "stata/help"
do "stata/tests/certify_tippingtrace.do"
```

### Cross-Language Parity Certification
```powershell
python benchmarks/run_cross_language_cert.py
```

### Declarative Study Runner & Interactive Playground
- **Run a declarative study specification:** `python -m pytippingtrace.cli run-spec --spec examples/study_spec.yaml`
- **Interactive Browser Playground:** Open `website/index.html` locally (no server or CDN required) to explore bifurcated tipping IRFs, pre-shock EWS ramps, dual-ledger rebound waterfalls, multi-scale `scalebridge` curves, and live referee scorecards.
- **Flagship Vignettes:** Runnable scripts in `vignettes/01_climate_agriculture_tipping.py`, `vignettes/02_trade_chokepoint_contagion.py`, and `vignettes/03_ecological_watershed_ews.py`.
- **v1.1 Additions:** Generalized Pareto peaks-over-threshold & 3+ hazard C-vine indexing, simultaneous sup-$t$ uniform IRF bands, staggered cohort hysteresis without forbidden comparisons, sparse CSR/Matrix network exposure & Borusyak–Hull–Jaravel shift-share recentering, full Spatial-Network HAC parity across Python/R/Stata, native Stata `ereturn` posting, R S3 `summary()`/`plot()`/`tidy()` methods & `.Rd` docs, HTML/Markdown Referee-Readiness Scorecards, and SVG Replication Badges.
