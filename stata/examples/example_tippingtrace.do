*! example_tippingtrace.do - Standalone Stata example for tippingtrace v2.1.1
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)
*! Requires no Python installation; run directly in Stata 16+.

clear all
set more off
version 16.0
set seed 2026

* Use local ado/help paths if running from stata/examples/ in the repository
capture confirm file "..\ado\tippingtrace.ado"
if _rc == 0 {
    adopath ++ "..\ado"
    adopath ++ "..\help"
}

* ---------------------------------------------------------------------------
* 1. Build a sparse ring network weights dataset (weights_sparse contract)
* ---------------------------------------------------------------------------
tempfile w_dta
clear
set obs 48
gen str8 source_id = ""
gen str8 target_id = ""
gen double weight = 0.5
gen str12 edge_type = "trade"
gen str16 run_id = "example_run"

local row = 1
forvalues i = 1/24 {
    local j1 = mod(`i', 24) + 1
    local j2 = mod(`i' + 22, 24) + 1
    local si : display %02.0f `i'
    local sj1 : display %02.0f `j1'
    local sj2 : display %02.0f `j2'

    quietly replace source_id = "U`si'" in `row'
    quietly replace target_id = "U`sj1'" in `row'
    local ++row

    quietly replace source_id = "U`si'" in `row'
    quietly replace target_id = "U`sj2'" in `row'
    local ++row
}
quietly save `"`w_dta'"', replace

* ---------------------------------------------------------------------------
* 2. Simulate a 24-unit x 25-period tipping & telecoupled spillover panel
* ---------------------------------------------------------------------------
clear
set obs 600
gen long u_num = ceil(_n / 25)
gen int time_id = mod(_n - 1, 25) + 1
gen str8 unit_id = "U" + string(u_num, "%02.0f")
gen str16 run_id = "example_run"

* Vulnerability strata (1 = low, 2 = medium, 3 = high)
gen int vuln_tier = mod(u_num - 1, 3) + 1

* Exogenous upstream origin shock and local compound stress index
gen double origin_shock = rnormal(0, 1)
gen double compound_index = 0.75 * origin_shock + 0.35 * rnormal(0, 1)

* Baseline state variable spanning [0, 1] with tipping threshold at 0.60
gen double state_var = (time_id - 1) / 24 * 0.85 + 0.15 * (u_num / 24)
replace state_var = min(max(state_var + 0.05 * rnormal(0, 1), 0), 1)

* Strictly lagged pre-shock fragility indicator (critical slowing down proxy)
bysort u_num (time_id): gen double fragility_index = 0.25 + 0.60 * state_var[_n-1] if _n > 1
replace fragility_index = 0.25 if missing(fragility_index)

* First-order neighbor spillover shock across the ring network
gen double wx_true = 0
forvalues t = 1/25 {
    forvalues i = 1/24 {
        local j1 = mod(`i', 24) + 1
        local j2 = mod(`i' + 22, 24) + 1
        quietly summarize compound_index if u_num == `j1' & time_id == `t', meanonly
        local x1 = r(mean)
        quietly summarize compound_index if u_num == `j2' & time_id == `t', meanonly
        local x2 = r(mean)
        quietly replace wx_true = 0.5 * (`x1' + `x2') if u_num == `i' & time_id == `t'
    }
}

* Outcome y with regime tipping, fragility amplification, hysteresis & spillover
gen byte high_reg = (state_var > 0.60)
bysort u_num (time_id): gen byte ever_crossed = sum(high_reg) > 0
gen double unit_fe = 0.40 * sin(u_num)
gen double time_fe = 0.05 * time_id
gen double y = 2.0 + unit_fe + time_fe ///
    - 0.25 * compound_index ///
    - 0.85 * high_reg * compound_index ///
    - 0.30 * fragility_index * compound_index ///
    - 0.40 * ever_crossed ///
    - 0.45 * wx_true ///
    + 0.25 * rnormal(0, 1)

drop u_num wx_true high_reg ever_crossed unit_fe time_fe

* ---------------------------------------------------------------------------
* 3. State-dependent Local Projections (CR1 & Spatial-Network HAC)
* ---------------------------------------------------------------------------
tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.60) ///
    horizons(0 1 2 3) fragility(fragility_index)
estimates store lp_cr1

tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.60) ///
    horizons(0 1 2 3) vcov(spatial_hac) weights(`"`w_dta'"')
estimates store lp_hac

* ---------------------------------------------------------------------------
* 4. Threshold Grid Search & Hysteresis Asymmetry
* ---------------------------------------------------------------------------
tippingtrace threshold y, shock(compound_index) state(state_var) ///
    threshold(0.60) ngrid(15)
di as text "Estimated threshold tau_hat = " %6.4f e(tau_hat) ///
    " | beta_low = " %6.4f e(beta_low) ///
    " | beta_high = " %6.4f e(beta_high) ///
    " | post_crossing = " %6.4f e(beta_post_crossing)

* ---------------------------------------------------------------------------
* 5. Telecoupled Spillover 2SLS IV + Anderson-Rubin Weak-IV Confidence Set
* ---------------------------------------------------------------------------
tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights(`"`w_dta'"') nosecondorder
di as text "Own Direct = " %6.4f e(b_own_direct) ///
    " | Spillover(1) = " %6.4f e(b_spillover_1) ///
    " | First-stage F = " %6.2f e(first_stage_f) ///
    " | AR p(0) = " %6.4f e(ar_p_zero) ///
    " | AR 95% CI = [" %6.4f e(ar_ci_low) ", " %6.4f e(ar_ci_high) "]"
estimates store iv_cr1

tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights(`"`w_dta'"') nosecondorder vcov(spatial_hac)
estimates store iv_hac

estimates table lp_cr1 lp_hac iv_cr1 iv_hac, b(%7.4f) se(%7.4f)

* ---------------------------------------------------------------------------
* 6. Distributional Strata Heterogeneity & Lead Placebo Falsification
* ---------------------------------------------------------------------------
tippingtrace distributional y, shock(compound_index) strata(vuln_tier) lower(0.0)
tippingtrace falsify y, shock(compound_index) leads(1 2)

di as result "TIPPINGTRACE STATA EXAMPLE COMPLETED SUCCESSFULLY"
