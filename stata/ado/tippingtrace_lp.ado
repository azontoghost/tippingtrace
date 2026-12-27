*! tippingtrace_lp.ado v1.1.0 - State-dependent Local Projections (native ereturn + spatial HAC)
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_lp, eclass
    version 16.0
    syntax varname(numeric) [if] [in] , SHOCK(varname numeric) STATE(varname numeric) ///
        [THReshold(real 0.65) HORizons(numlist integer >=0) SMOOTH GAMMA(real 12.0) ///
        CONtrols(varlist numeric) UNIT(varname) TIME(varname numeric) ///
        VCOV(string) WEIGHTS(string) HACLAGS(integer 2) RHO(real 0.35) ///
        FRAGility(varname numeric) SAVEirf(string) SAVEcoef(string) RUNid(string)]

    capture mata: (void) tt_version()
    if _rc != 0 {
        quietly findfile ltippingtrace.mata
        quietly do `"`r(fn)'"'
    }

    marksample touse_if, novarlist
    tempvar orig_obs
    quietly gen long `orig_obs' = _n

    local y "`varlist'"
    if "`unit'" == "" {
        local unit : char _dta[_TSpanel]
        if "`unit'" == "" local unit "unit_id"
    }
    if "`time'" == "" {
        local time : char _dta[_TStvar]
        if "`time'" == "" local time "time_id"
    }
    if "`vcov'" == "" local vcov "cluster_unit"
    if "`horizons'" == "" local horizons "0 1 2 3 4"
    if "`runid'" == "" {
        capture confirm variable run_id
        if _rc == 0 local runid = run_id[1]
    }

    preserve

    local unit_for_w "`unit'"
    capture confirm string variable `unit'
    if _rc != 0 {
        tempvar unit_str_tmp
        quietly gen str32 `unit_str_tmp' = string(`unit')
        local unit_for_w "`unit_str_tmp'"
    }

    local w_tmp_arg ""
    if "`vcov'" == "spatial_hac" & `"`weights'"' != "" {
        tempfile panel_saved w_tmp
        quietly save `"`panel_saved'"', replace
        tippingtrace_io read using `"`weights'"', artifact("weights_sparse") clear
        quietly save `"`w_tmp'"', replace
        use `"`panel_saved'"', clear
        local w_tmp_arg `"`w_tmp'"'
    }

    tempvar uid tid state_lag reg_w shock_low shock_high y_lag1 y_lead touse

    egen long `uid' = group(`unit')
    egen long `tid' = group(`time')
    sort `uid' `time'
    quietly xtset `uid' `time'

    quietly gen double `state_lag' = L1.`state'
    if "`smooth'" != "" {
        quietly gen double `reg_w' = 1 / (1 + exp(min(max(-`gamma' * (`state_lag' - `threshold'), -50), 50))) if !missing(`state_lag')
        local est_name "lp_smooth"
    }
    else {
        quietly gen double `reg_w' = (`state_lag' >= `threshold') if !missing(`state_lag')
        local est_name "lp_sharp"
    }

    quietly gen double `shock_low' = (1 - `reg_w') * `shock'
    quietly gen double `shock_high' = `reg_w' * `shock'
    quietly gen double `y_lag1' = L1.`y'

    local xvars "`shock_low' `shock_high' `controls' `y_lag1'"
    local xstripes "low_regime high_regime `controls' y_lag1"

    tempfile irf_dta coef_dta
    tempname irf_post coef_post
    postfile `irf_post' long horizon str20 regime double(estimate se ci_low ci_high p_value) long n_obs str20 estimator str10 language str32 run_id using `"`irf_dta'"', replace
    postfile `coef_post' str32 model str32 term double(estimate se t_stat p_value) long n_obs str20 vcov_type double first_stage_f byte(weak_iv_flag spatial_confound_flag collider_risk_flag) double conservation_residual str10 language str32 run_id using `"`coef_dta'"', replace

    tempname b_post V_post
    tempfile esamp_file
    local post_scalars ""
    local first_h = 1
    local n_obs_main = 0
    local df_t_main = 1
    local ssr_main = 0

    foreach h of local horizons {
        capture drop `y_lead'
        if `h' == 0 {
            quietly gen double `y_lead' = `y'
        }
        else {
            quietly gen double `y_lead' = F`h'.`y'
        }
        capture drop `touse'
        mark `touse'
        markout `touse' `y_lead' `xvars' `uid' `tid'
        quietly replace `touse' = `touse' & `touse_if'

        mata: tt_run_feols_stata_ext("`y_lead'", "`xvars'", "`uid'", "`tid'", "`touse'", "`vcov'", `"`w_tmp_arg'"', "`unit_for_w'", `haclags', `rho')
        matrix __b = r(beta)
        matrix __V = r(V)
        matrix __se = r(se)
        matrix __t = r(t_stat)
        matrix __p = r(p_value)
        matrix __clo = r(ci_low)
        matrix __chi = r(ci_high)
        local n_obs = r(n_obs)
        local df_t = r(df_t)
        local ssr_h = r(ssr)

        if `first_h' == 1 {
            matrix `b_post' = __b
            matrix `V_post' = __V
            local n_obs_main = `n_obs'
            local df_t_main = `df_t'
            local ssr_main = `ssr_h'
            mata: tt_save_esamp_file("`orig_obs'", "`touse'", `"`esamp_file'"')
            local first_h = 0
        }

        forvalues j = 1/2 {
            local reg_lbl = cond(`j' == 1, "low_regime", "high_regime")
            local est_v = __b[1, `j']
            local se_v  = __se[1, `j']
            local t_v   = __t[1, `j']
            local p_v   = __p[1, `j']
            local clo_v = __clo[1, `j']
            local chi_v = __chi[1, `j']

            post `irf_post' (`h') ("`reg_lbl'") (`est_v') (`se_v') (`clo_v') (`chi_v') (`p_v') (`n_obs') ("`est_name'") ("stata") ("`runid'")
            post `coef_post' ("`est_name'_h`h'") ("`reg_lbl'") (`est_v') (`se_v') (`t_v') (`p_v') (`n_obs') ("`vcov'") (.) (0) (0) (0) (0.0) ("stata") ("`runid'")

            if `j' == 1 {
                local b_lo_h`h' = `est_v'
                local se_lo_h`h' = `se_v'
            }
            else {
                local b_hi_h`h' = `est_v'
                local se_hi_h`h' = `se_v'
            }
        }
        local n_obs_h`h' = `n_obs'
    }

    local has_frag = 0
    if "`fragility'" != "" {
        local has_frag = 1
        tempvar frag_lag shock_x_frag touse_f
        quietly gen double `frag_lag' = L1.`fragility'
        quietly gen double `shock_x_frag' = `shock' * `frag_lag'
        mark `touse_f'
        markout `touse_f' `y' `shock' `frag_lag' `shock_x_frag' `uid' `tid'
        quietly replace `touse_f' = `touse_f' & `touse_if'
        mata: tt_run_feols_stata_ext("`y'", "`shock' `frag_lag' `shock_x_frag'", "`uid'", "`tid'", "`touse_f'", "`vcov'", `"`w_tmp_arg'"', "`unit_for_w'", `haclags', `rho')
        matrix __bf = r(beta)
        matrix __sef = r(se)
        matrix __tf = r(t_stat)
        matrix __pf = r(p_value)
        local n_obs_f = r(n_obs)
        local fterms "shock fragility_lag shock_x_fragility"
        forvalues k = 1/3 {
            local fnm : word `k' of `fterms'
            post `coef_post' ("fragility_interaction") ("`fnm'") (__bf[1,`k']) (__sef[1,`k']) (__tf[1,`k']) (__pf[1,`k']) (`n_obs_f') ("`vcov'") (.) (0) (0) (0) (0.0) ("stata") ("`runid'")
        }
        local b_frag_v = __bf[1, 3]
        local se_frag_v = __sef[1, 3]
        local p_frag_v = __pf[1, 3]
    }

    postclose `irf_post'
    postclose `coef_post'

    if `"`saveirf'"' != "" {
        use `"`irf_dta'"', clear
        tippingtrace_io write using `"`saveirf'"', artifact("irf_regimes") replace
    }
    if `"`savecoef'"' != "" {
        use `"`coef_dta'"', clear
        tippingtrace_io write using `"`savecoef'"', artifact("coef_diagnostics") replace
    }

    restore

    * Post native Stata e(b), e(V), e(N), e(sample), and scalars
    tempvar esamp_var
    quietly gen byte `esamp_var' = 0
    mata: tt_load_esamp_file("`esamp_var'", `"`esamp_file'"')

    matrix colnames `b_post' = `xstripes'
    matrix colnames `V_post' = `xstripes'
    matrix rownames `V_post' = `xstripes'
    ereturn post `b_post' `V_post', esample(`esamp_var') obs(`n_obs_main') dof(`df_t_main') depname(`y')
    ereturn local cmd "tippingtrace_lp"
    ereturn local vcov "`vcov'"
    ereturn local estimator "`est_name'"
    ereturn local run_id "`runid'"
    local k_p = colsof(e(b))
    ereturn scalar rss = `ssr_main'
    ereturn scalar aic = `n_obs_main' * ln(max(`ssr_main' / max(`n_obs_main', 1), 1e-30)) + 2 * `k_p'
    ereturn scalar bic = `n_obs_main' * ln(max(`ssr_main' / max(`n_obs_main', 1), 1e-30)) + ln(max(`n_obs_main', 1)) * `k_p'

    foreach h of local horizons {
        ereturn scalar b_low_h`h' = `b_lo_h`h''
        ereturn scalar se_low_h`h' = `se_lo_h`h''
        ereturn scalar b_high_h`h' = `b_hi_h`h''
        ereturn scalar se_high_h`h' = `se_hi_h`h''
        ereturn scalar n_obs_h`h' = `n_obs_h`h''
    }
    if `has_frag' == 1 {
        ereturn scalar b_frag_inter = `b_frag_v'
        ereturn scalar se_frag_inter = `se_frag_v'
        ereturn scalar p_frag_inter = `p_frag_v'
    }

    di as text "tippingtrace_lp: completed (`est_name', vcov=`vcov', threshold=`threshold')."
    ereturn display
end
