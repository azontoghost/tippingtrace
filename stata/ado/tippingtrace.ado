*! tippingtrace.ado v1.1.0 - Unified command dispatcher (preserves e() and r() transparently)
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace
    version 16.0
    gettoken subcmd rest : 0
    if "`subcmd'" == "" {
        di as text "tippingtrace v1.1.0 - Subcommands: io, lp, threshold, hysteresis, spillover, rebound, distributional, falsify, manifest"
        exit 0
    }

    if "`subcmd'" == "io" {
        tippingtrace_io `rest'
    }
    else if "`subcmd'" == "lp" {
        tippingtrace_lp `rest'
    }
    else if "`subcmd'" == "threshold" {
        tippingtrace_threshold `rest'
    }
    else if "`subcmd'" == "hysteresis" {
        tippingtrace_threshold `rest' mode(hysteresis)
    }
    else if inlist("`subcmd'", "spillover", "rebound") {
        tippingtrace_spillover `rest'
    }
    else if "`subcmd'" == "distributional" {
        tippingtrace_distributional `rest'
    }
    else if "`subcmd'" == "falsify" {
        tippingtrace_falsify `rest'
    }
    else if "`subcmd'" == "manifest" {
        tippingtrace_manifest `rest'
    }
    else {
        di as error "tippingtrace: unknown subcommand '`subcmd''"
        exit 198
    }
end
