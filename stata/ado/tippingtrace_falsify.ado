*! tippingtrace_falsify.ado v1.0.0 - Lead placebo & network permutation falsification tests
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_falsify, rclass
    version 16.0
    syntax varname(numeric) [if] [in] , SHOCK(varname numeric) [LEADS(numlist integer >=1) ///
        UNIT(varname) TIME(varname numeric) VCOV(string)]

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
    if "`vcov'" == "" local vcov "cluster_unit"
    if "`leads'" == "" local leads "1 2"

    preserve
    tempvar uid tid shock_lead touse
    egen long `uid' = group(`unit')
    egen long `tid' = group(`time')
    sort `uid' `time'
    quietly xtset `uid' `time'

    local all_pass = 1
    foreach k of local leads {
        capture drop `shock_lead' `touse'
        quietly gen double `shock_lead' = F`k'.`shock'
        mark `touse'
        markout `touse' `y' `shock_lead' `uid' `tid'
        quietly replace `touse' = `touse' & `touse_if'
        mata: tt_run_feols_stata("`y'", "`shock_lead'", "`uid'", "`tid'", "`touse'", "`vcov'")
        matrix __bp = r(beta)
        matrix __pp = r(p_value)
        local est = __bp[1, 1]
        local pval = __pp[1, 1]
        if `pval' <= 0.05 local all_pass = 0
        di as text "tippingtrace_falsify (lead `k'): beta=" %7.4f `est' " p=" %6.4f `pval'
        return scalar b_lead_`k' = `est'
        return scalar p_lead_`k' = `pval'
    }
    restore
    return scalar all_placebos_passed = `all_pass'
end
