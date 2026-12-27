*! certify_guardrails.do - Econometric software guardrail certification for tippingtrace
*! Tests: set varabbrev off, xtset auto-detection, unbalanced panels + internal gaps,
*!        if/in subsetting, e(sample) preservation, lincom/nlcom/test/estimates table,
*!        information criteria (e(aic), e(bic)), and collinearity edge cases.

clear all
set more off
set varabbrev off
version 16.0
set seed 2026

adopath ++ "..\ado"
adopath ++ "..\help"

* ---------------------------------------------------------------------------
* 1. Build sparse ring weights for numeric entity_id (stringified "1".."20")
* ---------------------------------------------------------------------------
tempfile w_dta
clear
set obs 40
gen str8 source_id = ""
gen str8 target_id = ""
gen double weight = 0.5
gen str12 edge_type = "trade"
gen str16 run_id = "guardrail_run"

local row = 1
forvalues i = 1/20 {
    local j1 = mod(`i', 20) + 1
    local j2 = mod(`i' + 18, 20) + 1
    quietly replace source_id = "`i'" in `row'
    quietly replace target_id = "`j1'" in `row'
    local ++row
    quietly replace source_id = "`i'" in `row'
    quietly replace target_id = "`j2'" in `row'
    local ++row
}
quietly save `"`w_dta'"', replace

* ---------------------------------------------------------------------------
* 2. Simulate unbalanced panel with custom xtset names & internal gaps
* ---------------------------------------------------------------------------
clear
set obs 500
gen long entity_id = ceil(_n / 25)
gen int yr = 2000 + mod(_n - 1, 25)
gen str16 run_id = "guardrail_run"
gen int vuln_tier = mod(entity_id - 1, 3) + 1

* Create unbalanced panel (drop early years for entities 1-5) & internal gaps
drop if entity_id <= 5 & yr < 2004
drop if entity_id == 7 & inlist(yr, 2010, 2011)
drop if entity_id == 14 & yr == 2015

xtset entity_id yr

gen double origin_shock = rnormal(0, 1)
gen double compound_index = 0.75 * origin_shock + 0.35 * rnormal(0, 1)
gen double state_var = (yr - 2000) / 24 * 0.85 + 0.15 * (entity_id / 20)
replace state_var = min(max(state_var + 0.04 * rnormal(0, 1), 0), 1)
gen double fragility_index = 0.25 + 0.55 * L1.state_var
replace fragility_index = 0.25 if missing(fragility_index)

gen byte high_reg = (state_var > 0.60)
bysort entity_id (yr): gen byte ever_crossed = sum(high_reg) > 0
gen double y = 2.0 + 0.3 * sin(entity_id) + 0.04 * (yr - 2000) ///
    - 0.25 * compound_index - 0.85 * high_reg * compound_index ///
    - 0.30 * fragility_index * compound_index - 0.35 * ever_crossed ///
    + 0.25 * rnormal(0, 1)
drop high_reg ever_crossed

* ---------------------------------------------------------------------------
* 3. Verify xtset auto-detection, if/in subsetting, e(sample), AIC/BIC, post-est
* ---------------------------------------------------------------------------
tippingtrace lp y if yr >= 2005 in 1/440, shock(compound_index) state(state_var) ///
    threshold(0.60) horizons(0 1 2) fragility(fragility_index)
assert "`e(cmd)'" == "tippingtrace_lp"
assert e(N) > 0 & e(N) < _N
assert !missing(e(rss)) & !missing(e(aic)) & !missing(e(bic))
quietly count if e(sample)
assert r(N) == e(N)

* Post-estimation commands: lincom, nlcom, test, estimates store
lincom high_regime - low_regime
assert !missing(r(estimate)) & r(se) > 0
nlcom _b[high_regime] / _b[low_regime]
test high_regime = low_regime
assert !missing(r(p))
estimates store lp_guard

* Threshold + hysteresis with if/in and e(sample)
tippingtrace threshold y if yr >= 2005, shock(compound_index) state(state_var) ///
    threshold(0.60) ngrid(12)
assert "`e(cmd)'" == "tippingtrace_threshold"
quietly count if e(sample)
assert r(N) == e(N)

* Spillover 2SLS IV with numeric xtset entity_id, if subset, and e(sample)
tippingtrace spillover y if yr >= 2004, shock(compound_index) originiv(origin_shock) ///
    weights(`"`w_dta'"') nosecondorder
assert "`e(cmd)'" == "tippingtrace_spillover"
quietly count if e(sample)
assert r(N) == e(N)
lincom own_direct + network_spillover_1
estimates store iv_guard

estimates table lp_guard iv_guard, b(%7.4f) se(%7.4f)

* Distributional & falsify with if/in & xtset auto-detection
tippingtrace distributional y if yr >= 2004, shock(compound_index) strata(vuln_tier) lower(0.0)
assert r(n_obs) > 0
tippingtrace falsify y if yr >= 2004, shock(compound_index) leads(1 2)
assert !missing(r(b_lead_1))

* ---------------------------------------------------------------------------
* 4. Collinearity edge case: exact collinear control in controls()
* ---------------------------------------------------------------------------
gen double col_ctrl = 2.0 * compound_index
tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.60) ///
    horizons(0 1) controls(col_ctrl)
assert !missing(e(b_high_h0)) & e(N) > 0

set varabbrev on
di as result "TIPPINGTRACE GUARDRAILS CERTIFICATION PASSED"
