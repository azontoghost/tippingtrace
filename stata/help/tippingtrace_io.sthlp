{smcl}
{* *! version 1.0.0 07dec2026}{...}
{title:Title}

{phang}
{bf:tippingtrace io} {hline 2} Dual-Mode Apache Parquet and Stata Contract Bridge

{title:Syntax}

{p 8 17 2}
{cmd:tippingtrace io} {cmd:read}|{cmd:write} {cmd:using} {it:filename} [{cmd:,} {opt art:ifact(string)} {opt mode(string)} {opt clear} {opt replace}]

{title:Description}

{pstd}
Provides seamless Apache Parquet read/write interoperability. Under {cmd:mode(auto)}, attempts Stata's built-in Python API ({cmd:pyarrow}) first and falls back automatically to the companion schema-validated {cmd:.dta} bridge or CLI bridge while validating contract columns and {cmd:run_id} provenance.

{title:Author}

{pstd}
Samuel Asumadu Sarkodie (Corresponding Author), El99Link Research and Technologies LTD, Kumasi, Ghana, {browse "https://orcid.org/0000-0001-5035-5983":ORCID 0000-0001-5035-5983}.
