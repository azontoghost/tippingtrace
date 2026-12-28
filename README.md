# `tippingtrace` (`v2.1.1`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643126.svg)](https://doi.org/10.5281/zenodo.25643126)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azontoghost/tippingtrace)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/azontoghost/tippingtrace/main)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/azontoghost/tippingtrace)

**Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics across Python, R, and Stata**

`tippingtrace` is a polyglot open-source package suite (`pytippingtrace`, `rtippingtrace`, and `tippingtrace` in Stata) linked via a typed Apache Parquet contract (`schemas/contract.json`, schema version `1.0.0`) with an automatic schema-validated Stata binary bridge and a machine-auditable provenance ledger (`manifest.json`).

## Author & Attribution

- **Author:** Samuel Asumadu Sarkodie (Corresponding Author)
- **Affiliation:** El99Link Research and Technologies LTD, Kumasi, Ghana
- **Email:** [asumadusarkodiesamuel@yahoo.com](mailto:asumadusarkodiesamuel@yahoo.com)
- **ORCID:** [https://orcid.org/0000-0001-5035-5983](https://orcid.org/0000-0001-5035-5983)
- **License:** Apache-2.0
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
pip install pytippingtrace
# Or from local source:
cd python
pip install -e .
pytest tests -v
```

### R (`rtippingtrace`)
```r
remotes::install_github("azontoghost/tippingtrace", subdir = "r")
```
```powershell
# Or from local source:
R CMD INSTALL --no-multiarch -l .r_lib r
Rscript r/tests/run_tests.R
```

### Stata (`tippingtrace`)
Install directly from GitHub (including the standalone example script via `net get`), or add `stata/ado` and `stata/help` to your `adopath`:
```stata
net install tippingtrace, from("https://raw.githubusercontent.com/azontoghost/tippingtrace/main/stata") replace
net get tippingtrace, from("https://raw.githubusercontent.com/azontoghost/tippingtrace/main/stata") replace
do example_tippingtrace.do
```
```stata
* Example workflow on any panel with unit_id and time_id:
tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.60) horizons(0 1 2 3) fragility(fragility_index)
tippingtrace threshold y, shock(compound_index) state(state_var) threshold(0.60) ngrid(15)
tippingtrace spillover y, shock(compound_index) originiv(origin_shock) weights("weights_sparse.parquet") nosecondorder
tippingtrace distributional y, shock(compound_index) strata(vuln_tier) lower(0.0)
tippingtrace falsify y, shock(compound_index) leads(1 2)

* Or run the full certification suite locally:
adopath ++ "stata/ado"
adopath ++ "stata/help"
do "stata/tests/certify_tippingtrace.do"
```

### Cross-Language Parity Certification
```powershell
python benchmarks/run_cross_language_cert.py
```

### Declarative Study Runner, Project Scaffolder & Interactive Playground
- **Scaffold a replication workspace:** `tippingtrace init my_study`
- **Export a 1-page executive policy brief:** `tippingtrace policy-brief --input outputs/summary.json --out-dir outputs/`
- **Run a declarative study specification:** `python -m pytippingtrace.cli run-spec --spec examples/study_spec.yaml`
- **Interactive Browser Playground:** [https://azontoghost.github.io/tippingtrace/](https://azontoghost.github.io/tippingtrace/) (or open `website/index.html` locally with no server or CDN required) to explore bifurcated tipping IRFs, pre-shock EWS ramps, dual-ledger rebound waterfalls, multi-scale `scalebridge` curves, global fragility/telecoupling maps, and live referee scorecards.
- **Flagship Vignettes:** Runnable scripts in `vignettes/01_climate_agriculture_tipping.py`, `vignettes/02_trade_chokepoint_contagion.py`, and `vignettes/03_ecological_watershed_ews.py`.
- **v1.2 Additions:** Weak-IV-robust Anderson–Rubin confidence sets (`compute_anderson_rubin_ci` / `tt_anderson_rubin_ci`), policy-dependent Markov regime-switching counterfactuals, cross-fitted DML nuisance residualization, out-of-core PyArrow Parquet streaming, rich Jupyter `_repr_html_()` cards, one-command `online-appendix` LaTeX generator, exact in-browser Two-Way FE + CR1 CSV solver with shareable URL hash state, and `COMMUNITY_STUDIES.md`.

## Citation
```bibtex
@software{sarkodie2026tippingtrace,
  author    = {Sarkodie, Samuel Asumadu},
  title     = {tippingtrace: Polyglot Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics},
  year      = {2026},
  version   = {2.1.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25643126},
  url       = {https://doi.org/10.5281/zenodo.25643126}
}
```
