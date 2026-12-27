*! ltippingtrace.mata v1.0.0 - Mata econometric kernel for tippingtrace
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

mata:
mata set matastrict off

real scalar tt_version()
{
    return(1)
}

real colvector _tt_dense_index(real colvector idx)
{
    real colvector u, out
    real scalar n, m, i, lo, hi, mid
    u = uniqrows(idx)
    m = rows(u)
    n = rows(idx)
    if (m == max(idx) & min(idx) == 1) return(idx)
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        lo = 1; hi = m
        while (lo <= hi) {
            mid = floor((lo + hi) / 2)
            if (u[mid] == idx[i]) {
                out[i] = mid
                break
            }
            else if (u[mid] < idx[i]) lo = mid + 1
            else hi = mid - 1
        }
    }
    return(out)
}

real matrix tt_demean_fe(real matrix M, real colvector u_idx, real colvector t_idx, real scalar tol, real scalar max_iter)
{
    real matrix A, prev, u_sums, t_sums
    real colvector u_counts, t_counts
    real scalar n, k, n_u, n_t, i, iter, diff

    A = M
    n = rows(A)
    k = cols(A)
    n_u = max(u_idx)
    n_t = max(t_idx)

    u_counts = J(n_u, 1, 0)
    t_counts = J(n_t, 1, 0)
    for (i = 1; i <= n; i++) {
        u_counts[u_idx[i]] = u_counts[u_idx[i]] + 1
        t_counts[t_idx[i]] = t_counts[t_idx[i]] + 1
    }

    for (iter = 1; iter <= max_iter; iter++) {
        prev = A
        u_sums = J(n_u, k, 0)
        for (i = 1; i <= n; i++) {
            u_sums[u_idx[i], .] = u_sums[u_idx[i], .] + A[i, .]
        }
        u_sums = u_sums :/ u_counts
        for (i = 1; i <= n; i++) {
            A[i, .] = A[i, .] - u_sums[u_idx[i], .]
        }

        t_sums = J(n_t, k, 0)
        for (i = 1; i <= n; i++) {
            t_sums[t_idx[i], .] = t_sums[t_idx[i], .] + A[i, .]
        }
        t_sums = t_sums :/ t_counts
        for (i = 1; i <= n; i++) {
            A[i, .] = A[i, .] - t_sums[t_idx[i], .]
        }

        diff = max(abs(A - prev))
        if (diff < tol) break
    }
    return(A)
}

real matrix tt_psd_clip(real matrix M)
{
    real matrix sym, V, Vout
    real vector evals
    sym = 0.5 * (M + M')
    symeigensystem(sym, V, evals)
    evals = colmax((evals \ J(1, cols(evals), 0)))
    Vout = V * diag(evals) * V'
    return(0.5 * (Vout + Vout'))
}

real matrix tt_cluster_meat(real matrix X, real colvector resid, real colvector cl_idx)
{
    real scalar n, k, g, i
    real matrix scores, g_scores
    n = rows(X)
    k = cols(X)
    g = max(cl_idx)
    scores = X :* resid
    g_scores = J(g, k, 0)
    for (i = 1; i <= n; i++) {
        g_scores[cl_idx[i], .] = g_scores[cl_idx[i], .] + scores[i, .]
    }
    return(cross(g_scores, g_scores))
}

real matrix tt_vcov_cr1(real matrix X_tilde, real colvector resid, real colvector u_idx, real colvector t_idx, real matrix bread)
{
    real scalar n, k, n_u, n_t, k_eff, adj
    real matrix meat
    n = rows(X_tilde)
    k = cols(X_tilde)
    n_u = max(u_idx)
    n_t = max(t_idx)
    meat = tt_cluster_meat(X_tilde, resid, u_idx)
    k_eff = min((n - 1, k + max((n_t - 1, 0))))
    adj = (n_u / max((n_u - 1, 1))) * ((n - 1) / max((n - k_eff, 1)))
    return(adj * (bread * meat * bread))
}

real matrix tt_vcov_twoway(real matrix X_tilde, real colvector resid, real colvector u_idx, real colvector t_idx, real matrix bread)
{
    real scalar n, k, n_u, n_t, n_ut, k_u, k_t, k_full, i
    real colvector ut_idx
    real matrix m_u, m_t, m_ut, V_u, V_t, V_ut
    n = rows(X_tilde)
    k = cols(X_tilde)
    n_u = max(u_idx)
    n_t = max(t_idx)
    ut_idx = (u_idx :- 1) :* n_t :+ t_idx
    // Re-index ut_idx densely 1..n_ut
    real vector seen
    real scalar nxt
    seen = J(n_u * n_t, 1, 0)
    nxt = 0
    for (i = 1; i <= n; i++) {
        if (seen[ut_idx[i]] == 0) {
            nxt = nxt + 1
            seen[ut_idx[i]] = nxt
        }
        ut_idx[i] = seen[ut_idx[i]]
    }
    n_ut = nxt
    m_u = tt_cluster_meat(X_tilde, resid, u_idx)
    m_t = tt_cluster_meat(X_tilde, resid, t_idx)
    m_ut = tt_cluster_meat(X_tilde, resid, ut_idx)

    k_u = min((n - 1, k + max((n_t - 1, 0))))
    k_t = min((n - 1, k + max((n_u - 1, 0))))
    k_full = min((n - 1, k + max((n_u + n_t - 1, 0))))

    V_u = (n_u / max((n_u - 1, 1))) * ((n - 1) / max((n - k_u, 1))) * (bread * m_u * bread)
    V_t = (n_t / max((n_t - 1, 1))) * ((n - 1) / max((n - k_t, 1))) * (bread * m_t * bread)
    V_ut = (n_ut / max((n_ut - 1, 1))) * ((n - 1) / max((n - k_full, 1))) * (bread * m_ut * bread)
    return(tt_psd_clip(V_u + V_t - V_ut))
}

real matrix _tt_load_W_from_dta(string scalar w_dta, string vector unit_list)
{
    real scalar n_u, i, s_idx, t_idx
    real matrix W
    real colvector rs, w_col
    string colvector src_col, tgt_col
    transmorphic scalar map
    string scalar cur_f

    n_u = length(unit_list)
    W = J(n_u, n_u, 0)
    map = asarray_create("string", 1)
    for (i = 1; i <= n_u; i++) {
        asarray(map, unit_list[i], i)
    }

    cur_f = st_framecurrent()
    stata("capture frame drop __tt_w_frame")
    stata("frame create __tt_w_frame")
    st_framecurrent("__tt_w_frame")
    stata("use " + char(34) + w_dta + char(34) + ", clear")
    src_col = st_sdata(., "source_id")
    tgt_col = st_sdata(., "target_id")
    w_col = st_data(., "weight")
    st_framecurrent(cur_f)
    stata("capture frame drop __tt_w_frame")

    for (i = 1; i <= rows(src_col); i++) {
        if (asarray_contains(map, src_col[i]) & asarray_contains(map, tgt_col[i])) {
            s_idx = asarray(map, src_col[i])
            t_idx = asarray(map, tgt_col[i])
            if (s_idx != t_idx) {
                W[t_idx, s_idx] = W[t_idx, s_idx] + w_col[i]
            }
        }
    }
    rs = rowsum(W)
    for (i = 1; i <= n_u; i++) {
        if (rs[i] > 1e-12) W[i, .] = W[i, .] / rs[i]
    }
    return(W)
}

real matrix tt_vcov_spatial_hac(real matrix X_tilde, real colvector resid, real colvector u_idx,
                                real colvector t_idx, real colvector u_raw, real matrix bread,
                                real matrix W_sym, real scalar hac_lags, real scalar spatial_rho)
{
    real scalar n, k, n_u, n_t, n_w, i, tp, lag, w_lag, k_eff_full, adj
    real matrix scores, K_s, meat, S_t_dk, Sm, S_now, S_prev, cov_l
    transmorphic scalar S_list

    n = rows(X_tilde)
    k = cols(X_tilde)
    n_u = max(u_idx)
    n_t = max(t_idx)
    scores = X_tilde :* resid
    meat = J(k, k, 0)

    if (rows(W_sym) > 0) {
        n_w = rows(W_sym)
        K_s = I(n_w) + spatial_rho * W_sym + (spatial_rho ^ 2) * (W_sym * W_sym)
        S_list = asarray_create("real", 1)
        for (tp = 1; tp <= n_t; tp++) {
            asarray(S_list, tp, J(n_w, k, 0))
        }
        for (i = 1; i <= n; i++) {
            Sm = asarray(S_list, t_idx[i])
            Sm[u_raw[i], .] = Sm[u_raw[i], .] + scores[i, .]
            asarray(S_list, t_idx[i], Sm)
        }
        for (tp = 1; tp <= n_t; tp++) {
            Sm = asarray(S_list, tp)
            meat = meat + cross(Sm, K_s * Sm)
        }
        if (hac_lags >= 1) {
            for (lag = 1; lag <= hac_lags; lag++) {
                w_lag = 1.0 - lag / (hac_lags + 1.0)
                if (n_t > lag) {
                    for (tp = lag + 1; tp <= n_t; tp++) {
                        S_now = asarray(S_list, tp)
                        S_prev = asarray(S_list, tp - lag)
                        cov_l = cross(S_now, K_s * S_prev)
                        meat = meat + w_lag * (cov_l + cov_l')
                    }
                }
            }
        }
    }
    else {
        S_t_dk = J(n_t, k, 0)
        for (i = 1; i <= n; i++) {
            S_t_dk[t_idx[i], .] = S_t_dk[t_idx[i], .] + scores[i, .]
        }
        meat = cross(S_t_dk, S_t_dk)
        if (hac_lags >= 1 & n_t > 1) {
            for (lag = 1; lag <= hac_lags; lag++) {
                if (n_t <= lag) break
                w_lag = 1.0 - lag / (hac_lags + 1.0)
                cov_l = cross(S_t_dk[(lag + 1)..n_t, .], S_t_dk[1..(n_t - lag), .])
                meat = meat + w_lag * (cov_l + cov_l')
            }
        }
    }

    k_eff_full = min((n - 1, k + max((n_u + n_t - 1, 0))))
    adj = (n - 1) / max((n - k_eff_full, 1))
    return(tt_psd_clip(adj * (bread * meat * bread)))
}

void tt_feols_mata_ext(real colvector y, real matrix X, real colvector u_idx_in, real colvector t_idx_in, string scalar vcov_type,
                       real matrix W_sym, real scalar hac_lags, real scalar spatial_rho,
                       real colvector beta_out, real matrix V_out, real colvector resid_out, real scalar ssr_out, real scalar df_out)
{
    real colvector y_t, u_idx, t_idx
    real matrix X_t, XtX, bread
    real scalar n, n_u, n_t
    u_idx = _tt_dense_index(u_idx_in)
    t_idx = _tt_dense_index(t_idx_in)
    n = rows(X)
    n_u = max(u_idx)
    n_t = max(t_idx)

    y_t = tt_demean_fe(y, u_idx, t_idx, 1e-12, 2000)
    X_t = tt_demean_fe(X, u_idx, t_idx, 1e-12, 2000)
    XtX = cross(X_t, X_t)
    bread = invsym(XtX)
    beta_out = bread * cross(X_t, y_t)
    resid_out = y_t - X_t * beta_out
    ssr_out = sum(resid_out :^ 2)

    if (vcov_type == "cluster_twoway") {
        V_out = tt_vcov_twoway(X_t, resid_out, u_idx, t_idx, bread)
        df_out = max((min((n_u, n_t)) - 1, 1))
    }
    else if (vcov_type == "spatial_hac") {
        V_out = tt_vcov_spatial_hac(X_t, resid_out, u_idx, t_idx, u_idx_in, bread, W_sym, hac_lags, spatial_rho)
        df_out = max((n_u - 1, 1))
    }
    else {
        V_out = tt_vcov_cr1(X_t, resid_out, u_idx, t_idx, bread)
        df_out = max((n_u - 1, 1))
    }
    V_out = 0.5 * (V_out + V_out')
}

void tt_feols_mata(real colvector y, real matrix X, real colvector u_idx_in, real colvector t_idx_in, string scalar vcov_type,
                   real colvector beta_out, real matrix V_out, real colvector resid_out, real scalar ssr_out, real scalar df_out)
{
    tt_feols_mata_ext(y, X, u_idx_in, t_idx_in, vcov_type, J(0, 0, 0), 2, 0.35, beta_out, V_out, resid_out, ssr_out, df_out)
}

void tt_run_feols_stata_ext(string scalar yname, string scalar xnames, string scalar uname, string scalar tname,
                            string scalar touse, string scalar vcov_type, string scalar w_dta, string scalar unit_var,
                            real scalar hac_lags, real scalar spatial_rho)
{
    real matrix data, X, V, W, W_sym
    real colvector y, u_idx, t_idx, beta, resid, se, t_stat, p_val, ci_lo, ci_hi, u_full
    string colvector u_str_full, u_list
    real scalar k, ssr, df_t, t_crit, n_u_tot, i
    string rowvector xvars

    xvars = tokens(xnames)
    k = cols(xvars)
    data = st_data(., (yname, xvars, uname, tname), touse)
    y = data[., 1]
    X = data[., 2..(k + 1)]
    u_idx = data[., k + 2]
    t_idx = data[., k + 3]

    W_sym = J(0, 0, 0)
    if (vcov_type == "spatial_hac" & w_dta != "" & unit_var != "") {
        u_full = st_data(., uname)
        u_str_full = st_sdata(., unit_var)
        n_u_tot = max(u_full)
        u_list = J(n_u_tot, 1, "")
        for (i = 1; i <= rows(u_full); i++) u_list[u_full[i]] = u_str_full[i]
        W = _tt_load_W_from_dta(w_dta, u_list)
        W_sym = 0.5 * (W + W')
    }

    tt_feols_mata_ext(y, X, u_idx, t_idx, vcov_type, W_sym, hac_lags, spatial_rho, beta, V, resid, ssr, df_t)
    se = sqrt(rowmax((diagonal(V), J(k, 1, 0))))
    t_stat = beta :/ se
    p_val = 2 * ttail(df_t, abs(t_stat))
    t_crit = invttail(df_t, 0.025)
    ci_lo = beta - t_crit * se
    ci_hi = beta + t_crit * se

    st_matrix("r(beta)", beta')
    st_matrix("r(V)", V)
    st_matrix("r(se)", se')
    st_matrix("r(t_stat)", t_stat')
    st_matrix("r(p_value)", p_val')
    st_matrix("r(ci_low)", ci_lo')
    st_matrix("r(ci_high)", ci_hi')
    st_numscalar("r(n_obs)", rows(y))
    st_numscalar("r(ssr)", ssr)
    st_numscalar("r(df_t)", df_t)
}

void tt_run_feols_stata(string scalar yname, string scalar xnames, string scalar uname, string scalar tname, string scalar touse, string scalar vcov_type)
{
    tt_run_feols_stata_ext(yname, xnames, uname, tname, touse, vcov_type, "", "", 2, 0.35)
}

void tt_run_iv2sls_stata_ext(string scalar yname, string scalar xnames, string scalar znames, string scalar uname, string scalar tname,
                             string scalar touse, string scalar vcov_type, real scalar exog_dim,
                             string scalar w_dta, string scalar unit_var, real scalar hac_lags, real scalar spatial_rho)
{
    real matrix data, X, Z, X_t, Z_t, Pi, X_hat, XhX, bread, V, X_ex, Z_excl, P_ex, Z_r, W, W_sym
    real colvector y, u_idx, t_idx, u_raw, y_t, beta, resid, se, t_stat, p_val, endog_1, endog_r, b_fs, e_fs, u_full
    string colvector u_str_full, u_list
    real scalar kx, kz, n, n_u, n_t, df_t, ssr_r, ssr_u, df_fs, fs_f, n_u_tot, i
    string rowvector xvars, zvars

    xvars = tokens(xnames)
    zvars = tokens(znames)
    kx = cols(xvars)
    kz = cols(zvars)
    data = st_data(., (yname, xvars, zvars, uname, tname), touse)
    n = rows(data)
    y = data[., 1]
    X = data[., 2..(kx + 1)]
    Z = data[., (kx + 2)..(kx + kz + 1)]
    u_raw = data[., kx + kz + 2]
    u_idx = _tt_dense_index(u_raw)
    t_idx = _tt_dense_index(data[., kx + kz + 3])
    n_u = max(u_idx)
    n_t = max(t_idx)

    y_t = tt_demean_fe(y, u_idx, t_idx, 1e-12, 2000)
    X_t = tt_demean_fe(X, u_idx, t_idx, 1e-12, 2000)
    Z_t = tt_demean_fe(Z, u_idx, t_idx, 1e-12, 2000)

    Pi = invsym(cross(Z_t, Z_t)) * cross(Z_t, X_t)
    X_hat = Z_t * Pi
    XhX = cross(X_hat, X_t)
    bread = invsym(XhX)
    beta = bread * cross(X_hat, y_t)
    resid = y_t - X_t * beta

    if (vcov_type == "cluster_twoway") {
        V = tt_vcov_twoway(X_hat, resid, u_idx, t_idx, bread)
        df_t = max((min((n_u, n_t)) - 1, 1))
    }
    else if (vcov_type == "spatial_hac") {
        W_sym = J(0, 0, 0)
        if (w_dta != "" & unit_var != "") {
            u_full = st_data(., uname)
            u_str_full = st_sdata(., unit_var)
            n_u_tot = max(u_full)
            u_list = J(n_u_tot, 1, "")
            for (i = 1; i <= rows(u_full); i++) u_list[u_full[i]] = u_str_full[i]
            W = _tt_load_W_from_dta(w_dta, u_list)
            W_sym = 0.5 * (W + W')
        }
        V = tt_vcov_spatial_hac(X_hat, resid, u_idx, t_idx, u_raw, bread, W_sym, hac_lags, spatial_rho)
        df_t = max((n_u - 1, 1))
    }
    else {
        V = tt_vcov_cr1(X_hat, resid, u_idx, t_idx, bread)
        df_t = max((n_u - 1, 1))
    }
    V = 0.5 * (V + V')

    se = sqrt(rowmax((diagonal(V), J(kx, 1, 0))))
    t_stat = beta :/ se
    p_val = 2 * ttail(df_t, abs(t_stat))

    X_ex = Z_t[., 1..exog_dim]
    Z_excl = Z_t[., (exog_dim + 1)..kz]
    endog_1 = X_t[., exog_dim + 1]
    P_ex = X_ex * invsym(cross(X_ex, X_ex)) * X_ex'
    endog_r = endog_1 - P_ex * endog_1
    Z_r = Z_excl - P_ex * Z_excl
    b_fs = invsym(cross(Z_r, Z_r)) * cross(Z_r, endog_r)
    e_fs = endog_r - Z_r * b_fs
    ssr_r = sum(endog_r :^ 2)
    ssr_u = sum(e_fs :^ 2)
    df_fs = max((n - n_u - n_t - kz, 1))
    fs_f = ((ssr_r - ssr_u) / max((cols(Z_r), 1))) / max((ssr_u / df_fs, 1e-12))

    st_matrix("r(beta)", beta')
    st_matrix("r(V)", V)
    st_matrix("r(se)", se')
    st_matrix("r(t_stat)", t_stat')
    st_matrix("r(p_value)", p_val')
    st_numscalar("r(n_obs)", n)
    st_numscalar("r(df_t)", df_t)
    st_numscalar("r(first_stage_f)", fs_f)
}

void tt_run_iv2sls_stata(string scalar yname, string scalar xnames, string scalar znames, string scalar uname, string scalar tname,
                         string scalar touse, string scalar vcov_type, real scalar exog_dim)
{
    tt_run_iv2sls_stata_ext(yname, xnames, znames, uname, tname, touse, vcov_type, exog_dim, "", "", 2, 0.35)
}

void tt_anderson_rubin_mata(string scalar yname, string scalar xnames, string scalar znames, string scalar uname, string scalar tname,
                            string scalar touse, real scalar exog_dim, real scalar center, real scalar half_width,
                            real scalar grid_points, real scalar alpha)
{
    real matrix data, X, Z, X_t, Z_t, X_ex, Z_excl, P_ex, Z_r, P_z
    real colvector y, y_t, u_idx, t_idx, endog_1, y_r, x_r, grid, f_vals, u0, proj_u, in_idx
    real scalar n, kx, kz, k_ex, k_z, df1, df2, f_crit, f_zero, p_zero, i, b0, ssr_p, ssr_perp, ci_lo, ci_hi, bounded, n_in
    string rowvector xvars, zvars

    xvars = tokens(xnames)
    zvars = tokens(znames)
    kx = cols(xvars)
    kz = cols(zvars)
    data = st_data(., (yname, xvars, zvars, uname, tname), touse)
    n = rows(data)
    y = data[., 1]
    X = data[., 2..(kx + 1)]
    Z = data[., (kx + 2)..(kx + kz + 1)]
    u_idx = _tt_dense_index(data[., kx + kz + 2])
    t_idx = _tt_dense_index(data[., kx + kz + 3])

    y_t = tt_demean_fe(y, u_idx, t_idx, 1e-12, 2000)
    X_t = tt_demean_fe(X, u_idx, t_idx, 1e-12, 2000)
    Z_t = tt_demean_fe(Z, u_idx, t_idx, 1e-12, 2000)

    endog_1 = X_t[., exog_dim + 1]
    Z_excl = Z_t[., (exog_dim + 1)..kz]
    if (exog_dim > 0) {
        X_ex = Z_t[., 1..exog_dim]
        P_ex = X_ex * pinv(cross(X_ex, X_ex)) * X_ex'
        y_r = y_t - P_ex * y_t
        x_r = endog_1 - P_ex * endog_1
        Z_r = Z_excl - P_ex * Z_excl
        k_ex = exog_dim
    }
    else {
        y_r = y_t
        x_r = endog_1
        Z_r = Z_excl
        k_ex = 0
    }

    k_z = cols(Z_r)
    P_z = Z_r * pinv(cross(Z_r, Z_r)) * Z_r'
    df1 = max((k_z, 1))
    df2 = max((n - k_ex - k_z, 1))
    f_crit = invFtail(df1, df2, alpha)

    u0 = y_r
    proj_u = P_z * u0
    ssr_p = sum(proj_u :^ 2)
    ssr_perp = sum((u0 - proj_u) :^ 2)
    f_zero = (ssr_p / df1) / max((ssr_perp / df2, 1e-12))
    p_zero = Ftail(df1, df2, f_zero)

    grid = rangen(center - half_width, center + half_width, grid_points)
    f_vals = J(grid_points, 1, .)
    for (i = 1; i <= grid_points; i++) {
        b0 = grid[i]
        u0 = y_r - b0 * x_r
        proj_u = P_z * u0
        ssr_p = sum(proj_u :^ 2)
        ssr_perp = sum((u0 - proj_u) :^ 2)
        f_vals[i] = (ssr_p / df1) / max((ssr_perp / df2, 1e-12))
    }

    in_idx = select(grid, f_vals :<= f_crit)
    n_in = rows(in_idx)
    bounded = (n_in > 0 & n_in < grid_points)
    ci_lo = (n_in > 0 ? in_idx[1] : .)
    ci_hi = (n_in > 0 ? in_idx[n_in] : .)

    st_numscalar("r(ar_p_zero)", p_zero)
    st_numscalar("r(ar_f_zero)", f_zero)
    st_numscalar("r(ar_ci_low)", ci_lo)
    st_numscalar("r(ar_ci_high)", ci_hi)
    st_numscalar("r(ar_bounded)", bounded)
}

void tt_save_esamp_file(string scalar orig_obs_var, string scalar touse_var, string scalar fname)
{
    real colvector idx
    real scalar fh
    idx = st_data(., orig_obs_var, touse_var)
    if (fileexists(fname)) unlink(fname)
    fh = fopen(fname, "w")
    fputmatrix(fh, idx)
    fclose(fh)
}

void tt_load_esamp_file(string scalar esamp_var, string scalar fname)
{
    real colvector idx, flag
    real scalar fh, n
    n = st_nobs()
    flag = J(n, 1, 0)
    fh = fopen(fname, "r")
    idx = fgetmatrix(fh)
    fclose(fh)
    if (rows(idx) > 0) flag[idx] = J(rows(idx), 1, 1)
    st_store(., esamp_var, flag)
}

end
