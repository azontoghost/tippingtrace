{smcl}
{* *! version 1.0.0 07dec2026}{...}
{viewerjumpto "Syntax" "tippingtrace##syntax"}{...}
{viewerjumpto "Description" "tippingtrace##description"}{...}
{viewerjumpto "Subcommands" "tippingtrace##subcommands"}{...}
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

{marker author}{...}
{title:Author}

{pstd}
Samuel Asumadu Sarkodie (Corresponding Author){break}
El99Link Research and Technologies LTD, Kumasi, Ghana{break}
Email: {browse "mailto:asumadusarkodiesamuel@yahoo.com":asumadusarkodiesamuel@yahoo.com}{break}
ORCID: {browse "https://orcid.org/0000-0001-5035-5983":https://orcid.org/0000-0001-5035-5983}
