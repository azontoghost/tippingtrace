*! tippingtrace_distributional.ado v1.0.0 - Strata/quantile heterogeneity & corridor exceedance
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_distributional, rclass
    version 16.0
    syntax varname(numeric) [if] [in] , SHOCK(varname numeric) [STRata(varname) ///
        LOWer(real 0.0) UPPer(string) UNIT(varname) TIME(varname numeric) VCOV(string)]

    capture mata: (void) tt_version()
    if _rc != 0 {
        quietly findfile ltippingtrace.mata
        quietly do `"`r(fn)'"'
    }

    marksample touse_if, novarlist

    local y "`varlist'"
    if "`unit'" == "" {
        local unit : char _dta[_TSpanel]
        if "`unit'" == "" local unit "unit_id"
    }
    if "`time'" == "" {
        local time : char _dta[_TStvar]
        if "`time'" == "" local time "time_id"
    }
    if "`strata'" == "" local strata "vuln_tier"
    if "`vcov'" == "" local vcov "cluster_unit"

    preserve
    tempvar uid tid exceeded
    egen long `uid' = group(`unit')
    egen long `tid' = group(`time')

    * Corridor exceedance rate
    if "`upper'" != "" {
        quietly gen byte `exceeded' = (`y' < `lower' | `y' > `upper') if !missing(`y') & `touse_if'
    }
    else {
        quietly gen byte `exceeded' = (`y' < `lower') if !missing(`y') & `touse_if'
    }
    quietly summarize `exceeded' if `touse_if'
    local exc_rate = r(mean)

    * Strata heterogeneity interacted two-way FE
    quietly levelsof `strata' if `touse_if', local(tiers)
    local x_strata ""
    local n_tiers = 0
    foreach tr of local tiers {
        local ++n_tiers
        tempvar st_`n_tiers'
        quietly gen double `st_`n_tiers'' = (`strata' == `tr') * `shock'
        local x_strata "`x_strata' `st_`n_tiers''"
    }

    tempvar touse
    mark `touse'
    markout `touse' `y' `x_strata' `uid' `tid'
    quietly replace `touse' = `touse' & `touse_if'
    mata: tt_run_feols_stata("`y'", "`x_strata'", "`uid'", "`tid'", "`touse'", "`vcov'")
    matrix __bd = r(beta)
    matrix __sed = r(se)
    local n_obs = r(n_obs)

    local k = 0
    foreach tr of local tiers {
        local ++k
        return scalar b_tier_`tr' = __bd[1, `k']
        return scalar se_tier_`tr' = __sed[1, `k']
    }

    * Median FE quantile approximation via qreg on demeaned y & shock
    tempvar y_dm x_dm
    quietly gen double `y_dm' = .
    quietly gen double `x_dm' = .
    mata: tt_store_demeaned("`y'", "`shock'", "`uid'", "`tid'", "`touse'", "`y_dm'", "`x_dm'")
    quietly qreg `y_dm' `x_dm' if `touse', quantile(0.5) nolog
    local b_q50 = _b[`x_dm']

    restore
    di as text "tippingtrace_distributional: exceedance_rate=" %6.4f `exc_rate' " q50_slope=" %7.4f `b_q50'
    return scalar exceedance_rate = `exc_rate'
    return scalar b_q50 = `b_q50'
    return scalar n_obs = `n_obs'
end

mata:
mata set matastrict off
void tt_store_demeaned(string scalar yname, string scalar xname, string scalar uname, string scalar tname,
                       string scalar touse, string scalar out_y, string scalar out_x)
{
    real matrix data
    real colvector y_t, x_t
    data = st_data(., (yname, xname, uname, tname), touse)
    y_t = tt_demean_fe(data[., 1], data[., 3], data[., 4], 1e-12, 2000)
    x_t = tt_demean_fe(data[., 2], data[., 3], data[., 4], 1e-12, 2000)
    st_store(., out_y, touse, y_t)
    st_store(., out_x, touse, x_t)
}
end
