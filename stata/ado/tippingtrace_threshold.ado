*! tippingtrace_threshold.ado v1.1.0 - Threshold grid search & hysteresis asymmetry tests (eclass)
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_threshold, eclass
    version 16.0
    syntax varname(numeric) [if] [in] , SHOCK(varname numeric) STATE(varname numeric) ///
        [MODE(string) THReshold(real 0.65) NGrid(integer 20) TRIM(real 0.15) ///
        UNIT(varname) TIME(varname numeric) VCOV(string)]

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
    if "`mode'" == "" local mode "both"

    preserve
    tempfile esamp_file
    tempvar uid tid state_lag
    egen long `uid' = group(`unit')
    egen long `tid' = group(`time')
    sort `uid' `time'
    quietly xtset `uid' `time'

    tempname b_post V_post
    local has_post = 0
    local n_obs_post = 0
    local df_t_post = 1
    local stripes_post ""

    local did_th = 0
    if inlist("`mode'", "threshold", "both") {
        local did_th = 1
        quietly gen double `state_lag' = L1.`state'
        tempvar touse_th s_low s_high
        mark `touse_th'
        markout `touse_th' `y' `shock' `state_lag' `uid' `tid'
        quietly replace `touse_th' = `touse_th' & `touse_if'

        mata: tt_run_feols_stata("`y'", "`shock'", "`uid'", "`tid'", "`touse_th'", "`vcov'")
        local ssr_lin = r(ssr)
        local n_obs_th = r(n_obs)

        local lo_pct = `trim' * 100
        local hi_pct = (1 - `trim') * 100
        quietly _pctile `state_lag' if `touse_th', percentiles(`lo_pct' `hi_pct')
        local q_lo = r(r1)
        local q_hi = r(r2)
        local step = (`q_hi' - `q_lo') / max(`ngrid' - 1, 1)

        local best_ssr = 1e30
        local best_tau = `q_lo'
        local best_blo = 0
        local best_bhi = 0

        forvalues g = 0/`=`ngrid'-1' {
            local tau_c = `q_lo' + `g' * `step'
            quietly count if `touse_th' & `state_lag' >= `tau_c'
            local n_hi = r(N)
            local frac = `n_hi' / `n_obs_th'
            if `frac' < 0.05 | `frac' > 0.95 continue

            capture drop `s_low' `s_high'
            quietly gen double `s_low' = (`state_lag' < `tau_c') * `shock'
            quietly gen double `s_high' = (`state_lag' >= `tau_c') * `shock'
            mata: tt_run_feols_stata("`y'", "`s_low' `s_high'", "`uid'", "`tid'", "`touse_th'", "`vcov'")
            local ssr_c = r(ssr)
            if `ssr_c' < `best_ssr' {
                local best_ssr = `ssr_c'
                local best_tau = `tau_c'
                matrix __bt = r(beta)
                matrix `b_post' = r(beta)
                matrix `V_post' = r(V)
                local n_obs_post = r(n_obs)
                local df_t_post = r(df_t)
                local stripes_post "shock_low shock_high"
                local has_post = 1
                mata: tt_save_esamp_file("`orig_obs'", "`touse_th'", `"`esamp_file'"')
                local best_blo = __bt[1, 1]
                local best_bhi = __bt[1, 2]
            }
        }
        local sup_f = (`ssr_lin' - `best_ssr') / max(`best_ssr' / max(`n_obs_th' - 2, 1), 1e-12)
        di as text "tippingtrace_threshold: tau_hat=" %6.4f `best_tau' " beta_low=" %7.4f `best_blo' " beta_high=" %7.4f `best_bhi' " supF=" %7.2f `sup_f'
    }

    local did_hy = 0
    if inlist("`mode'", "hysteresis", "both") {
        local did_hy = 1
        tempvar d_shock shock_pos shock_neg crossed ind touse_hy
        quietly gen double `d_shock' = D1.`shock'
        quietly gen double `shock_pos' = max(`d_shock', 0) if !missing(`d_shock')
        quietly gen double `shock_neg' = max(-`d_shock', 0) if !missing(`d_shock')
        quietly gen double `ind' = cond(missing(L1.`state'), 0, (L1.`state' >= `threshold'))
        by `uid' (`time'): gen double `crossed' = sum(`ind') > 0
        mark `touse_hy'
        markout `touse_hy' `y' `shock_pos' `shock_neg' `crossed' `uid' `tid'
        quietly replace `touse_hy' = `touse_hy' & `touse_if'

        mata: tt_run_feols_stata("`y'", "`shock_pos' `shock_neg' `crossed'", "`uid'", "`tid'", "`touse_hy'", "`vcov'")
        matrix __bh = r(beta)
        matrix __seh = r(se)
        matrix __ph = r(p_value)
        matrix __Vh = r(V)
        local n_obs_hy = r(n_obs)
        local df_t = r(df_t)

        matrix `b_post' = __bh
        matrix `V_post' = __Vh
        local n_obs_post = `n_obs_hy'
        local df_t_post = `df_t'
        local stripes_post "shock_pos shock_neg post_crossing"
        local has_post = 1
        mata: tt_save_esamp_file("`orig_obs'", "`touse_hy'", `"`esamp_file'"')

        local asym_diff = __bh[1, 1] + __bh[1, 2]
        local var_diff = __Vh[1, 1] + __Vh[2, 2] + 2 * __Vh[1, 2]
        local wald_t = `asym_diff' / sqrt(max(`var_diff', 1e-15))
        local asym_p = 2 * ttail(`df_t', abs(`wald_t'))

        local b_pos_v = __bh[1, 1]
        local b_neg_v = __bh[1, 2]
        local b_post_v = __bh[1, 3]
        local se_post_v = __seh[1, 3]
        local p_post_v = __ph[1, 3]
        di as text "tippingtrace_hysteresis: post_crossing=" %7.4f `b_post_v' " (p=" %6.4f `p_post_v' ") asym_diff=" %7.4f `asym_diff' " (p=" %6.4f `asym_p' ")"
    }

    restore

    if `has_post' == 1 {
        tempvar esamp_var
        quietly gen byte `esamp_var' = 0
        mata: tt_load_esamp_file("`esamp_var'", `"`esamp_file'"')
        matrix colnames `b_post' = `stripes_post'
        matrix colnames `V_post' = `stripes_post'
        matrix rownames `V_post' = `stripes_post'
        ereturn post `b_post' `V_post', esample(`esamp_var') obs(`n_obs_post') dof(`df_t_post') depname(`y')
    }
    ereturn local cmd "tippingtrace_threshold"
    ereturn local vcov "`vcov'"
    if `did_th' == 1 {
        ereturn scalar tau_hat = `best_tau'
        ereturn scalar beta_low = `best_blo'
        ereturn scalar beta_high = `best_bhi'
        ereturn scalar sup_f = `sup_f'
        ereturn scalar n_obs_th = `n_obs_th'
    }
    if `did_hy' == 1 {
        ereturn scalar beta_pos = `b_pos_v'
        ereturn scalar beta_neg = `b_neg_v'
        ereturn scalar beta_post_crossing = `b_post_v'
        ereturn scalar se_post_crossing = `se_post_v'
        ereturn scalar p_post_crossing = `p_post_v'
        ereturn scalar asymmetry_diff = `asym_diff'
        ereturn scalar asymmetry_p = `asym_p'
        ereturn scalar n_obs_hy = `n_obs_hy'
    }
end
