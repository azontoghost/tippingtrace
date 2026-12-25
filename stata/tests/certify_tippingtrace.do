*! certify_tippingtrace.do - Automated Stata certification suite for tippingtrace v1.1.0
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

clear all
set more off
version 16.0

adopath ++ "..\ado"
adopath ++ "..\help"

local cert_dir "_cert_tmp"
capture mkdir "`cert_dir'"
capture python set exec "C:\Users\asuma\AppData\Local\Programs\Python\Python310\python.exe"
python: import sys, os
python: sys.path.insert(0, os.path.abspath(os.path.join("..", "..", "python", "src")))
python: from pytippingtrace.cli import main as tt_cli
python: tt_cli(["benchmark", "--out-dir", os.path.abspath("_cert_tmp"), "--seed", "2026"])

* 1. Dual-mode I/O read + manifest verification
tippingtrace io read using "`cert_dir'\panel_compound.parquet", artifact("panel_compound") clear
assert r(n_obs) == 1440
local rid "`r(run_id)'"
assert "`rid'" != ""
tippingtrace manifest verify using "`cert_dir'\manifest.json", runid("`rid'")
assert r(verified) == 1

* 2. State-dependent LP (native ereturn) + estimates store + spatial_hac
tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.65) horizons(0 1 2 3 4) ///
    fragility(fragility_index) saveirf("`cert_dir'\stata_irf.dta") savecoef("`cert_dir'\stata_lp_coef.dta")
assert e(b_high_h0) < e(b_low_h0)
assert e(b_frag_inter) < -0.10
confirm matrix e(b)
confirm matrix e(V)
assert abs(_b[high_regime] - e(b_high_h0)) < 1e-12
estimates store lp_cr1

tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.65) horizons(0 1 2 3 4) ///
    vcov(spatial_hac) weights("`cert_dir'\weights_sparse.parquet")
assert e(se_high_h0) > 0
estimates store lp_hac

* 3. Threshold grid search & hysteresis asymmetry (eclass)
tippingtrace threshold y, shock(compound_index) state(state_var) threshold(0.65) ngrid(20)
assert abs(e(tau_hat) - 0.65) <= 0.12
assert e(beta_high) < e(beta_low)
assert e(beta_post_crossing) < -0.15

* 4. Telecoupled spillover 2SLS IV (native ereturn + spatial_hac)
tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights("`cert_dir'\weights_sparse.parquet") savecoef("`cert_dir'\stata_iv_coef.dta")
assert e(b_own_direct) < -0.30
assert e(b_spillover_1) < -0.20
assert e(first_stage_f) > 10.0
assert e(weak_iv_flag) == 0
assert e(conservation_residual) < 1e-9
assert !missing(e(ar_p_zero))
confirm matrix e(b)
confirm matrix e(V)
estimates store iv_cr1

tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights("`cert_dir'\weights_sparse.parquet") nosecondorder
assert !missing(e(ar_p_zero))
assert e(ar_ci_low) < e(ar_ci_high)
assert e(ar_bounded) == 1

tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights("`cert_dir'\weights_sparse.parquet") vcov(spatial_hac)
assert e(se_spillover_1) > 0
estimates store iv_hac

estimates table lp_cr1 lp_hac iv_cr1 iv_hac, b(%7.4f) se(%7.4f)

* 5. Distributional strata & corridor exceedance
tippingtrace distributional y, shock(compound_index) strata(vuln_tier) lower(0.0)
assert r(b_tier_3) < r(b_tier_1)

* 6. Lead placebo falsification
tippingtrace falsify y, shock(compound_index) leads(1 2)
assert !missing(r(b_lead_1))
assert !missing(r(p_lead_2))

di as result "TIPPINGTRACE STATA CERTIFICATION PASSED"
