{smcl}
{* *! version 1.0.0 07dec2026}{...}
{title:Title}

{phang}
{bf:tippingtrace spillover} {hline 2} Telecoupled Network 2SLS IV & Rebound Decomposition

{title:Syntax}

{p 8 17 2}
{cmd:tippingtrace spillover} {varname} {cmd:,} {opt shock(varname)} {opt originiv(varname)} {opt weights(filename)} [{it:options}]

{title:Description}

{pstd}
Separates own-unit direct shock effects, 1st-order network spillovers, and 2nd-order indirect propagation via exogenous origin instruments ({it:W * originiv}), automatically reporting first-stage F, weak-IV flags, spatial Moran's I confounding flags, collider risk flags, and dual-ledger rebound conservation residuals. Posts native {cmd:e(b)}, {cmd:e(V)}, and {cmd:e(N)} compatible with {cmd:estimates table} and {cmd:esttab}, and supports {opt vcov(spatial_hac)}.

{title:Author}

{pstd}
Samuel Asumadu Sarkodie (Corresponding Author), El99Link Research and Technologies LTD, Kumasi, Ghana, {browse "https://orcid.org/0000-0001-5035-5983":ORCID 0000-0001-5035-5983}.
