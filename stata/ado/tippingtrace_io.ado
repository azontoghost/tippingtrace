*! tippingtrace_io.ado v1.0.0 - Dual-mode Parquet & schema-validated .dta bridge
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_io, rclass
    version 16.0
    syntax anything(name=subcmd) using/ [, ARTifact(string) MODE(string) CLEAR REPlace]

    if "`mode'" == "" local mode "auto"
    if "`artifact'" == "" local artifact "panel_compound"

    local fpath `"`using'"'
    local io_mode ""

    if "`subcmd'" == "read" {
        if "`clear'" != "" clear
        local is_pq = regexm(lower(`"`fpath'"'), "\.parquet$")
        if `is_pq' {
            if inlist("`mode'", "auto", "python") {
                tempfile tmp_dta
                capture {
                    python: import pandas as pd, pyarrow.parquet as pq
                    python: df = pq.read_table(r"`fpath'").to_pandas()
                    python: df = df.assign(**{c: df[c].astype('int8') for c in df.select_dtypes(include=['bool']).columns})
                    python: df.to_stata(r"`tmp_dta'", write_index=False, version=118)
                }
                if _rc == 0 {
                    use `"`tmp_dta'"', clear
                    local io_mode "stata_python_parquet"
                }
            }
            if "`io_mode'" == "" & "`mode'" != "python" {
                local dta_path = regexr(`"`fpath'"', "\.parquet$", ".dta")
                capture confirm file `"`dta_path'"'
                if _rc == 0 {
                    use `"`dta_path'"', clear
                    local io_mode "dta_bridge"
                }
                else {
                    tempfile cli_dta
                    quietly shell python -m pytippingtrace.cli bridge-to-dta --parquet `"`fpath'"' --artifact "`artifact'" --dta `"`cli_dta'"'
                    use `"`cli_dta'"', clear
                    local io_mode "cli_pyarrow_bridge"
                }
            }
            if "`io_mode'" == "" {
                di as error "tippingtrace_io: failed to read Parquet file `fpath' under mode(`mode')"
                exit 601
            }
        }
        else {
            use `"`fpath'"', clear
            local io_mode "dta_direct"
        }

        * Validate contract required columns
        if "`artifact'" == "panel_compound" {
            foreach req in unit_id time_id region_id y shock_1 shock_2 compound_index state_var fragility_index origin_shock vuln_tier missing_flag run_id {
                confirm variable `req'
            }
        }
        else if "`artifact'" == "weights_sparse" {
            foreach req in source_id target_id weight edge_type run_id {
                confirm variable `req'
            }
        }
        quietly count
        local n_obs = r(N)
        local run_val = ""
        capture confirm variable run_id
        if _rc == 0 & `n_obs' > 0 {
            local run_val = run_id[1]
        }
        di as text "tippingtrace_io: loaded `n_obs' rows via `io_mode' (artifact=`artifact', run_id=`run_val')"
        return scalar n_obs = `n_obs'
        return local io_mode "`io_mode'"
        return local run_id "`run_val'"
        return local artifact "`artifact'"
    }
    else if "`subcmd'" == "write" {
        local is_pq = regexm(lower(`"`fpath'"'), "\.parquet$")
        if `is_pq' {
            local dta_path = regexr(`"`fpath'"', "\.parquet$", ".dta")
            save `"`dta_path'"', `replace'
            local wrote_pq 0
            if inlist("`mode'", "auto", "python") {
                capture {
                    python: import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
                    python: df = pd.read_stata(r"`dta_path'")
                    python: tbl = pa.Table.from_pandas(df, preserve_index=False)
                    python: pq.write_table(tbl, r"`fpath'", compression='snappy')
                }
                if _rc == 0 local wrote_pq 1
            }
            if `wrote_pq' == 0 {
                quietly shell python -m pytippingtrace.cli bridge-to-parquet --input `"`dta_path'"' --artifact "`artifact'" --parquet `"`fpath'"'
            }
            local io_mode "dual_parquet_dta"
        }
        else {
            save `"`fpath'"', `replace'
            local io_mode "dta_direct"
        }
        quietly count
        return scalar n_obs = r(N)
        return local io_mode "`io_mode'"
    }
    else {
        di as error "tippingtrace_io: unknown subcommand '`subcmd'' (expected read or write)"
        exit 198
    }
end
