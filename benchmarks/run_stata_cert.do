*! run_stata_cert.do - Stata parity runner (CR1 + Spatial-Network HAC + ereturn)
clear all
set more off
version 16.0

args cert_dir
capture log close
log using "`cert_dir'\stata_cert.log", text replace
adopath ++ "..\stata\ado"
adopath ++ "..\stata\help"

tippingtrace io read using "`cert_dir'\panel_compound.parquet", artifact("panel_compound") clear
local rid "`r(run_id)'"

tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.65) horizons(0 1 2 3 4) ///
    fragility(fragility_index) saveirf("`cert_dir'\stata_irf.dta") savecoef("`cert_dir'\stata_lp_coef.dta") runid("`rid'")
local b_frag = e(b_frag_inter)
local se_frag = e(se_frag_inter)

tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.65) horizons(0 1 2 3 4) ///
    vcov(spatial_hac) weights("`cert_dir'\weights_sparse.parquet") saveirf("`cert_dir'\stata_irf_hac.dta") runid("`rid'")

tippingtrace hysteresis y, shock(compound_index) state(state_var) threshold(0.65)
local b_post = e(beta_post_crossing)
local se_post = e(se_post_crossing)

tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights("`cert_dir'\weights_sparse.parquet") savecoef("`cert_dir'\stata_iv_coef.dta") runid("`rid'")
local fs_f = e(first_stage_f)
local w_flag = e(weak_iv_flag)
local c_res = e(conservation_residual)
local ar_p0 = e(ar_p_zero)
local ar_lo = e(ar_ci_low)
local ar_hi = e(ar_ci_high)

tippingtrace spillover y, shock(compound_index) originiv(origin_shock) ///
    weights("`cert_dir'\weights_sparse.parquet") vcov(spatial_hac) savecoef("`cert_dir'\stata_iv_hac.dta") runid("`rid'")

clear
set obs 1
gen double b_frag_inter = `b_frag'
gen double se_frag_inter = `se_frag'
gen double b_post_crossing = `b_post'
gen double se_post_crossing = `se_post'
gen double first_stage_f = `fs_f'
gen int weak_iv_flag = `w_flag'
gen double conservation_residual = `c_res'
gen double ar_p_zero = `ar_p0'
gen double ar_ci_low = `ar_lo'
gen double ar_ci_high = `ar_hi'
gen str32 run_id = "`rid'"
export delimited using "`cert_dir'\stata_summary.csv", replace

di as result "STATA PARITY RUN COMPLETE"
log close
