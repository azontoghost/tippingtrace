*! tippingtrace_spillover.ado v1.1.0 - Telecoupled spillover 2SLS IV, spatial HAC & rebound (eclass)
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_spillover, eclass
    version 16.0
    syntax varname(numeric) [if] [in] , SHOCK(varname numeric) ORIGINiv(varname numeric) WEIGHTS(string) ///
        [BADcontrol(varname numeric) NOSECONDorder UNIT(varname) TIME(varname numeric) ///
        VCOV(string) HACLAGS(integer 2) RHO(real 0.35) ///
        REBOUND TARGET(real 0.0) HAS_TARGET SAVEcoef(string) RUNid(string)]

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
    local inc_second = ("`nosecondorder'" == "")
    if "`runid'" == "" {
        capture confirm variable run_id
        if _rc == 0 local runid = run_id[1]
    }

    local unit_for_w "`unit'"
    capture confirm string variable `unit'
    if _rc != 0 {
        tempvar unit_str_tmp
        quietly gen str32 `unit_str_tmp' = string(`unit')
        local unit_for_w "`unit_str_tmp'"
    }

    preserve
    tempfile panel_tmp w_tmp esamp_file
    quietly save `"`panel_tmp'"', replace

    tippingtrace_io read using `"`weights'"', artifact("weights_sparse") clear
    quietly save `"`w_tmp'"', replace

    use `"`panel_tmp'"', clear
    tempvar uid tid wx_sp1 wz_iv1 w2x_sp2 w2z_iv2 touse
    egen long `uid' = group(`unit')
    egen long `tid' = group(`time')

    quietly gen double `wx_sp1' = .
    quietly gen double `wz_iv1' = .
    quietly gen double `w2x_sp2' = .
    quietly gen double `w2z_iv2' = .

    mata: tt_compute_network_vars(`"`w_tmp'"', "`unit_for_w'", "`uid'", "`tid'", "`shock'", "`originiv'", "`wx_sp1'", "`wz_iv1'", "`w2x_sp2'", "`w2z_iv2'")

    local exog_vars "`shock'"
    local exog_dim = 1
    local xstripes "own_direct"
    if "`badcontrol'" != "" {
        local exog_vars "`shock' `badcontrol'"
        local exog_dim = 2
        local xstripes "own_direct `badcontrol'"
    }

    if `inc_second' == 1 {
        local x_vars "`exog_vars' `wx_sp1' `w2x_sp2'"
        local z_vars "`exog_vars' `wz_iv1' `w2z_iv2'"
        local xstripes "`xstripes' network_spillover_1 network_indirect_2"
    }
    else {
        local x_vars "`exog_vars' `wx_sp1'"
        local z_vars "`exog_vars' `wz_iv1'"
        local xstripes "`xstripes' network_spillover_1"
    }

    mark `touse'
    markout `touse' `y' `x_vars' `z_vars' `uid' `tid'
    quietly replace `touse' = `touse' & `touse_if'
    mata: tt_save_esamp_file("`orig_obs'", "`touse'", `"`esamp_file'"')

    mata: tt_run_iv2sls_stata_ext("`y'", "`x_vars'", "`z_vars'", "`uid'", "`tid'", "`touse'", "`vcov'", `exog_dim', `"`w_tmp'"', "`unit_for_w'", `haclags', `rho')
    tempname b_post V_post
    matrix `b_post' = r(beta)
    matrix `V_post' = r(V)
    matrix __bi = r(beta)
    matrix __sei = r(se)
    matrix __ti = r(t_stat)
    matrix __pi = r(p_value)
    local n_obs = r(n_obs)
    local df_t = r(df_t)
    local fs_f = r(first_stage_f)
    local weak_flag = (`fs_f' < 10.0)

    local bad_arg = cond("`badcontrol'" != "", "`badcontrol'", "")
    mata: tt_spillover_diagnostics("`y'", "`x_vars'", "`bad_arg'", "`uid'", "`tid'", "`touse'", `"`w_tmp'"', "`unit_for_w'")
    local moran_i = r(moran_i)
    local moran_p = r(moran_p)
    local sp_flag = (abs(`moran_i') > 0.15 & `moran_p' < 0.05)
    local col_flag = r(collider_flag)

    local b_dir = __bi[1, 1]
    local se_dir = __sei[1, 1]
    local b_sp1 = __bi[1, `exog_dim' + 1]
    local se_sp1 = __sei[1, `exog_dim' + 1]
    local b_sp2 = cond(`inc_second' == 1, __bi[1, `exog_dim' + 2], 0.0)
    local se_sp2 = cond(`inc_second' == 1, __sei[1, `exog_dim' + 2], 0.0)

    mata: tt_anderson_rubin_mata("`y'", "`x_vars'", "`z_vars'", "`uid'", "`tid'", "`touse'", `exog_dim', `b_sp1', 3.0, 201, 0.05)
    local ar_p_zero = r(ar_p_zero)
    local ar_ci_low = r(ar_ci_low)
    local ar_ci_high = r(ar_ci_high)
    local ar_bounded = r(ar_bounded)

    tempvar u_mean obs_delta dir_comp net_comp reb_comp tot_rec
    by `uid', sort: egen double `u_mean' = mean(`y')
    quietly gen double `obs_delta' = `y' - `u_mean'
    quietly gen double `dir_comp' = `b_dir' * `shock'
    quietly gen double `net_comp' = `b_sp1' * `wx_sp1' + `b_sp2' * `w2x_sp2'
    quietly gen double `reb_comp' = `obs_delta' - (`dir_comp' + `net_comp')
    quietly summarize `reb_comp'
    local mean_reb = r(mean)
    quietly summarize `dir_comp'
    local mean_dir = r(mean)
    quietly summarize `net_comp'
    local mean_net = r(mean)
    quietly summarize `obs_delta'
    local sum_obs = r(sum)
    quietly gen double `tot_rec' = `dir_comp' + `net_comp' + `reb_comp'
    quietly summarize `tot_rec'
    local cons_res = abs(r(sum) - `sum_obs')

    if `"`savecoef'"' != "" {
        tempfile coef_dta
        tempname coef_post
        postfile `coef_post' str32 model str32 term double(estimate se t_stat p_value) long n_obs str20 vcov_type double first_stage_f byte(weak_iv_flag spatial_confound_flag collider_risk_flag) double conservation_residual str10 language str32 run_id using `"`coef_dta'"', replace
        local idx = 1
        post `coef_post' ("spillover_iv_2sls") ("own_direct") (__bi[1,`idx']) (__sei[1,`idx']) (__ti[1,`idx']) (__pi[1,`idx']) (`n_obs') ("`vcov'") (`fs_f') (`weak_flag') (`sp_flag') (`col_flag') (`cons_res') ("stata") ("`runid'")
        local idx = `idx' + 1
        if "`badcontrol'" != "" {
            post `coef_post' ("spillover_iv_2sls") ("`badcontrol'") (__bi[1,`idx']) (__sei[1,`idx']) (__ti[1,`idx']) (__pi[1,`idx']) (`n_obs') ("`vcov'") (`fs_f') (`weak_flag') (`sp_flag') (`col_flag') (`cons_res') ("stata") ("`runid'")
            local idx = `idx' + 1
        }
        post `coef_post' ("spillover_iv_2sls") ("network_spillover_1") (__bi[1,`idx']) (__sei[1,`idx']) (__ti[1,`idx']) (__pi[1,`idx']) (`n_obs') ("`vcov'") (`fs_f') (`weak_flag') (`sp_flag') (`col_flag') (`cons_res') ("stata") ("`runid'")
        if `inc_second' == 1 {
            local idx = `idx' + 1
            post `coef_post' ("spillover_iv_2sls") ("network_indirect_2") (__bi[1,`idx']) (__sei[1,`idx']) (__ti[1,`idx']) (__pi[1,`idx']) (`n_obs') ("`vcov'") (`fs_f') (`weak_flag') (`sp_flag') (`col_flag') (`cons_res') ("stata") ("`runid'")
        }
        postclose `coef_post'
        use `"`coef_dta'"', clear
        tippingtrace_io write using `"`savecoef'"', artifact("coef_diagnostics") replace
    }

    restore

    tempvar esamp_var
    quietly gen byte `esamp_var' = 0
    mata: tt_load_esamp_file("`esamp_var'", `"`esamp_file'"')

    matrix colnames `b_post' = `xstripes'
    matrix colnames `V_post' = `xstripes'
    matrix rownames `V_post' = `xstripes'
    ereturn post `b_post' `V_post', esample(`esamp_var') obs(`n_obs') dof(`df_t') depname(`y')
    ereturn local cmd "tippingtrace_spillover"
    ereturn local vcov "`vcov'"
    ereturn local run_id "`runid'"

    ereturn scalar b_own_direct = `b_dir'
    ereturn scalar se_own_direct = `se_dir'
    ereturn scalar b_spillover_1 = `b_sp1'
    ereturn scalar se_spillover_1 = `se_sp1'
    ereturn scalar b_spillover_2 = `b_sp2'
    if `inc_second' == 1 {
        ereturn scalar se_spillover_2 = `se_sp2'
    }
    ereturn scalar first_stage_f = `fs_f'
    ereturn scalar weak_iv_flag = `weak_flag'
    ereturn scalar moran_i = `moran_i'
    ereturn scalar spatial_confound_flag = `sp_flag'
    ereturn scalar collider_risk_flag = `col_flag'
    ereturn scalar mean_direct = `mean_dir'
    ereturn scalar mean_network = `mean_net'
    ereturn scalar mean_rebound = `mean_reb'
    ereturn scalar conservation_residual = `cons_res'
    ereturn scalar ar_p_zero = `ar_p_zero'
    ereturn scalar ar_ci_low = `ar_ci_low'
    ereturn scalar ar_ci_high = `ar_ci_high'
    ereturn scalar ar_bounded = `ar_bounded'

    di as text "tippingtrace_spillover: own=" %7.4f `b_dir' " sp1=" %7.4f `b_sp1' " sp2=" %7.4f `b_sp2' " F=" %7.2f `fs_f' " vcov=`vcov'"
    ereturn display
end

mata:
mata set matastrict off

void tt_compute_network_vars(string scalar w_dta, string scalar unit_var, string scalar uid_var, string scalar tid_var,
                             string scalar shock_var, string scalar orig_var,
                             string scalar out_wx, string scalar out_wz, string scalar out_w2x, string scalar out_w2z)
{
    real colvector uid, tid, x_v, z_v, wx_out, wz_out, w2x_out, w2z_out, vec_x, vec_z, wx, wz, w2x, w2z
    string colvector u_str, u_list
    real matrix W, W2
    real scalar n, n_u, n_t, i, t

    u_str = st_sdata(., unit_var)
    uid = st_data(., uid_var)
    tid = st_data(., tid_var)
    x_v = st_data(., shock_var)
    z_v = st_data(., orig_var)
    n = rows(uid)
    n_u = max(uid)
    n_t = max(tid)

    u_list = J(n_u, 1, "")
    for (i = 1; i <= n; i++) {
        u_list[uid[i]] = u_str[i]
    }

    W = _tt_load_W_from_dta(w_dta, u_list)
    W2 = W * W

    wx_out = J(n, 1, .)
    wz_out = J(n, 1, .)
    w2x_out = J(n, 1, .)
    w2z_out = J(n, 1, .)

    for (t = 1; t <= n_t; t++) {
        vec_x = J(n_u, 1, 0)
        vec_z = J(n_u, 1, 0)
        for (i = 1; i <= n; i++) {
            if (tid[i] == t) {
                if (!missing(x_v[i])) vec_x[uid[i]] = x_v[i]
                if (!missing(z_v[i])) vec_z[uid[i]] = z_v[i]
            }
        }
        wx = W * vec_x
        wz = W * vec_z
        w2x = W2 * vec_x
        w2z = W2 * vec_z
        for (i = 1; i <= n; i++) {
            if (tid[i] == t) {
                wx_out[i] = wx[uid[i]]
                wz_out[i] = wz[uid[i]]
                w2x_out[i] = w2x[uid[i]]
                w2z_out[i] = w2z[uid[i]]
            }
        }
    }

    st_store(., out_wx, wx_out)
    st_store(., out_wz, wz_out)
    st_store(., out_w2x, w2x_out)
    st_store(., out_w2z, w2z_out)
}

void tt_spillover_diagnostics(string scalar yname, string scalar xnames, string scalar badname,
                              string scalar uname, string scalar tname, string scalar touse,
                              string scalar w_dta, string scalar unit_var)
{
    real matrix data, X, X_t, W, W_sym
    real colvector y, y_t, u_idx, t_idx, beta, resid, bc, bc_t, x0, e_vec, e_c, pres
    string colvector u_str, u_list, xvars
    real scalar n, n_u, n_t, kx, i, t, num, den, s0, mi, se_i, z_i, p_i, col_flag
    real scalar cx, cy, b_cy, b_xy, pcx, b_cx, b_yx, pcy

    xvars = tokens(xnames)
    kx = cols(xvars)
    data = st_data(., (yname, xvars, uname, tname), touse)
    u_str = st_sdata(., unit_var, touse)
    n = rows(data)
    y = data[., 1]
    X = data[., 2..(kx + 1)]
    u_idx = _tt_dense_index(data[., kx + 2])
    t_idx = _tt_dense_index(data[., kx + 3])
    n_u = max(u_idx)
    n_t = max(t_idx)

    u_list = J(n_u, 1, "")
    for (i = 1; i <= n; i++) u_list[u_idx[i]] = u_str[i]
    W = _tt_load_W_from_dta(w_dta, u_list)
    W_sym = 0.5 * (W + W')

    y_t = tt_demean_fe(y, u_idx, t_idx, 1e-12, 2000)
    X_t = tt_demean_fe(X, u_idx, t_idx, 1e-12, 2000)
    beta = st_matrix("r(beta)")'
    resid = y_t - X_t * beta

    num = 0; den = 0; s0 = 0
    for (t = 1; t <= n_t; t++) {
        e_vec = J(n_u, 1, 0)
        pres = J(n_u, 1, 0)
        for (i = 1; i <= n; i++) {
            if (t_idx[i] == t) {
                e_vec[u_idx[i]] = resid[i]
                pres[u_idx[i]] = 1
            }
        }
        if (sum(pres) < 3) continue
        e_c = (e_vec :- (sum(e_vec) / sum(pres))) :* pres
        num = num + (e_c' * W_sym * e_c)
        den = den + sum(e_c :^ 2)
        s0 = s0 + sum(W_sym :* (pres * pres'))
    }
    if (den <= 1e-12 | s0 <= 1e-12) {
        mi = 0; p_i = 1
    }
    else {
        mi = (max((n, 4)) / s0) * (num / den)
        se_i = sqrt(1 / max((s0, 1)))
        z_i = mi / max((se_i, 1e-12))
        p_i = 2 * normal(-abs(z_i))
    }

    col_flag = 0
    if (badname != "") {
        bc = st_data(., badname, touse)
        bc_t = tt_demean_fe(bc, u_idx, t_idx, 1e-12, 2000)
        x0 = X_t[., 1]
        cx = abs(correlation((bc_t, x0))[1, 2])
        cy = abs(correlation((bc_t, y_t))[1, 2])
        b_cy = sum(bc_t :* y_t) / max((sum(y_t :^ 2), 1e-12))
        b_xy = sum(x0 :* y_t) / max((sum(y_t :^ 2), 1e-12))
        pcx = abs(correlation((bc_t - b_cy * y_t, x0 - b_xy * y_t))[1, 2])
        b_cx = sum(bc_t :* x0) / max((sum(x0 :^ 2), 1e-12))
        b_yx = sum(y_t :* x0) / max((sum(x0 :^ 2), 1e-12))
        pcy = abs(correlation((bc_t - b_cx * x0, y_t - b_yx * x0))[1, 2])
        if (max((cx, pcx)) > 0.35 & max((cy, pcy)) > 0.35) col_flag = 1
    }

    st_numscalar("r(moran_i)", mi)
    st_numscalar("r(moran_p)", p_i)
    st_numscalar("r(collider_flag)", col_flag)
}
end
