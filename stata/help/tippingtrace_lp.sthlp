{smcl}
{* *! version 1.0.0 07dec2026}{...}
{title:Title}

{phang}
{bf:tippingtrace lp} {hline 2} State-Dependent Local Projections and Fragility Coupling

{title:Syntax}

{p 8 17 2}
{cmd:tippingtrace lp} {varname} {cmd:,} {opt shock(varname)} {opt state(varname)} [{it:options}]

{title:Options}

{synoptset 24 tabbed}{...}
{synopt:{opt thr:eshold(#)}}Regime threshold on lagged state variable (default 0.65){p_end}
{synopt:{opt hor:izons(numlist)}}Projection horizons (default {cmd:0 1 2 3 4}){p_end}
{synopt:{opt smooth}}Use smooth logistic transition function{p_end}
{synopt:{opt gamma(#)}}Logistic steepness parameter (default 12.0){p_end}
{synopt:{opt frag:ility(varname)}}Include lagged EWS fragility interaction diagnostic{p_end}
{synopt:{opt vcov(string)}}Variance estimator: {cmd:cluster_unit} (default), {cmd:cluster_twoway}, or {cmd:spatial_hac}{p_end}
{synopt:{opt weights(filename)}}Sparse network weights Parquet/.dta file (for {cmd:spatial_hac}){p_end}
{synopt:{opt haclags(#)}}Bartlett temporal lag truncation for {cmd:spatial_hac} (default 2){p_end}
{synopt:{opt rho(#)}}Spatial network kernel decay for {cmd:spatial_hac} (default 0.35){p_end}
{synopt:{opt saveirf(filename)}}Export regime IRFs to Parquet/.dta contract{p_end}
{synopt:{opt savecoef(filename)}}Export coefficient diagnostics to Parquet/.dta contract{p_end}

{title:Author}

{pstd}
Samuel Asumadu Sarkodie (Corresponding Author), El99Link Research and Technologies LTD, Kumasi, Ghana, {browse "https://orcid.org/0000-0001-5035-5983":ORCID 0000-0001-5035-5983}.
