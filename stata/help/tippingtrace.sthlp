{smcl}
{* *! version 2.1.0 26dec2026}{...}
{viewerjumpto "Syntax" "tippingtrace##syntax"}{...}
{viewerjumpto "Description" "tippingtrace##description"}{...}
{viewerjumpto "Subcommands" "tippingtrace##subcommands"}{...}
{viewerjumpto "Examples" "tippingtrace##examples"}{...}
{viewerjumpto "Citation" "tippingtrace##citation"}{...}
{viewerjumpto "Author" "tippingtrace##author"}{...}
{title:Title}

{phang}
{bf:tippingtrace} {hline 2} Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics

{marker syntax}{...}
{title:Syntax}

{p 8 17 2}
{cmd:tippingtrace} {it:subcommand} ...

{marker description}{...}
{title:Description}

{pstd}
{cmd:tippingtrace} is the Stata companion to {cmd:pytippingtrace} (Python) and {cmd:rtippingtrace} (R), sharing an Apache Parquet schema contract (with automatic schema-validated {cmd:.dta} bridge fallback) and exact two-way fixed-effects CR1/two-way clustered variance estimation via Mata.

{marker subcommands}{...}
{title:Subcommands}

{synoptset 22 tabbed}{...}
{synopt:{helpb tippingtrace_io:io}}Dual-mode Apache Parquet and {cmd:.dta} contract reader/writer{p_end}
{synopt:{helpb tippingtrace_lp:lp}}State-dependent Local Projections and pre-shock EWS fragility coupling{p_end}
{synopt:{cmd:threshold}}Grid-search threshold panel and hysteresis asymmetry tests{p_end}
{synopt:{helpb tippingtrace_spillover:spillover}}Telecoupled network 2SLS IV, diagnostic flags, and rebound decomposition{p_end}
{synopt:{cmd:distributional}}Vulnerability strata heterogeneity, median FE quantile slope, and corridor exceedance{p_end}
{synopt:{cmd:falsify}}Lead/time-shift placebo balance tests{p_end}
{synopt:{cmd:manifest}}Machine-auditable provenance manifest verification{p_end}

{marker examples}{...}
{title:Examples}

{pstd}
Install the bundled standalone example script via {cmd:net get tippingtrace} and run {cmd:do example_tippingtrace.do}, or execute subcommands directly on a panel with {cmd:unit_id} and {cmd:time_id}:{p_end}

{phang2}{cmd:. tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.60) horizons(0 1 2 3) fragility(fragility_index)}{p_end}
{phang2}{cmd:. tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.60) horizons(0 1 2 3) vcov(spatial_hac) weights("weights_sparse.parquet")}{p_end}
{phang2}{cmd:. tippingtrace threshold y, shock(compound_index) state(state_var) threshold(0.60) ngrid(15)}{p_end}
{phang2}{cmd:. tippingtrace spillover y, shock(compound_index) originiv(origin_shock) weights("weights_sparse.parquet") nosecondorder}{p_end}
{phang2}{cmd:. tippingtrace spillover y, shock(compound_index) originiv(origin_shock) weights("weights_sparse.parquet") vcov(spatial_hac)}{p_end}
{phang2}{cmd:. tippingtrace distributional y, shock(compound_index) strata(vuln_tier) lower(0.0)}{p_end}
{phang2}{cmd:. tippingtrace falsify y, shock(compound_index) leads(1 2)}{p_end}

{marker citation}{...}
{title:Citation}

{pstd}
If you use {cmd:tippingtrace} in empirical or methodological research, please cite:{p_end}

{pstd}
Sarkodie, S. A. (2026). {it:tippingtrace: Polyglot Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics} (v2.1.0). Zenodo. {browse "https://doi.org/10.5281/zenodo.25643126":https://doi.org/10.5281/zenodo.25643126}{p_end}

{phang2}@software{sarkodie2026tippingtrace,{p_end}
{phang2}  author    = {Sarkodie, Samuel Asumadu},{p_end}
{phang2}  title     = {tippingtrace: Polyglot Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics},{p_end}
{phang2}  year      = {2026},{p_end}
{phang2}  version   = {2.1.0},{p_end}
{phang2}  publisher = {Zenodo},{p_end}
{phang2}  doi       = {10.5281/zenodo.25643126},{p_end}
{phang2}  url       = {https://doi.org/10.5281/zenodo.25643126}{p_end}
{phang2}}{p_end}

{marker author}{...}
{title:Author}

{pstd}
Samuel Asumadu Sarkodie (Corresponding Author){break}
El99Link Research and Technologies LTD, Kumasi, Ghana{break}
Email: {browse "mailto:asumadusarkodiesamuel@yahoo.com":asumadusarkodiesamuel@yahoo.com}{break}
ORCID: {browse "https://orcid.org/0000-0001-5035-5983":https://orcid.org/0000-0001-5035-5983}
