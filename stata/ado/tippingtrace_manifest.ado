*! tippingtrace_manifest.ado v1.0.0 - Machine-auditable manifest verification & logging
*! Author: Samuel Asumadu Sarkodie (ORCID: 0000-0001-5035-5983)

program define tippingtrace_manifest, rclass
    version 16.0
    syntax anything(name=action) using/ [, RUNid(string)]

    local mpath `"`using'"'
    if "`action'" == "verify" {
        confirm file `"`mpath'"'
        tempname fh
        file open `fh' using `"`mpath'"', read text
        local found_schema = 0
        local found_run = cond("`runid'" == "", 1, 0)
        file read `fh' line
        while r(eof) == 0 {
            if strpos(`"`line'"', "schema_version") > 0 local found_schema = 1
            if "`runid'" != "" {
                if strpos(`"`line'"', "`runid'") > 0 local found_run = 1
            }
            file read `fh' line
        }
        file close `fh'
        if `found_schema' == 0 | `found_run' == 0 {
            di as error "tippingtrace_manifest: manifest verification failed for `mpath'"
            exit 459
        }
        di as text "tippingtrace_manifest: verified `mpath' (run_id=`runid')"
        return scalar verified = 1
    }
    else {
        di as error "tippingtrace_manifest: unknown action '`action''"
        exit 198
    }
end
