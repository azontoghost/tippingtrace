"""Fetch open World Bank WDI Energy-Transition and Macro-Finance panels (1990-2022)."""

from __future__ import annotations

import gzip
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

COUNTRIES = [
    "USA", "CAN", "BRA", "ARG", "MEX", "COL", "GBR", "FRA", "DEU", "ESP",
    "ITA", "POL", "UKR", "IND", "CHN", "IDN", "THA", "VNM", "PAK", "BGD",
    "PHL", "JPN", "KOR", "AUS", "GHA", "NGA", "KEN", "ZAF", "ETH", "EGY",
    "MAR", "TZA", "UGA", "SEN", "CIV", "TUR", "SAU", "PER", "CHL", "MYS",
    "NZL", "NLD", "ROU", "HUN", "KAZ",
]

REGION_MAP = {
    "USA": "NAM", "CAN": "NAM",
    "BRA": "LAC", "ARG": "LAC", "MEX": "LAC", "COL": "LAC", "PER": "LAC", "CHL": "LAC",
    "GBR": "EUR", "FRA": "EUR", "DEU": "EUR", "ESP": "EUR", "ITA": "EUR", "POL": "EUR",
    "UKR": "EUR", "NLD": "EUR", "ROU": "EUR", "HUN": "EUR", "TUR": "EUR", "KAZ": "EUR",
    "IND": "ASIA", "CHN": "ASIA", "IDN": "ASIA", "THA": "ASIA", "VNM": "ASIA", "PAK": "ASIA",
    "BGD": "ASIA", "PHL": "ASIA", "JPN": "ASIA", "KOR": "ASIA", "MYS": "ASIA",
    "AUS": "OCE", "NZL": "OCE",
    "GHA": "SSA", "NGA": "SSA", "KEN": "SSA", "ZAF": "SSA", "ETH": "SSA", "TZA": "SSA",
    "UGA": "SSA", "SEN": "SSA", "CIV": "SSA",
    "EGY": "MENA", "MAR": "MENA", "SAU": "MENA",
}

COMMON_INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct",
    "NY.GDP.PCAP.KD": "gdp_pc_const2015",
    "FP.CPI.TOTL.ZG": "cpi_inflation_pct",
    "NE.TRD.GNFS.ZS": "trade_pct_gdp",
}

ENERGY_INDICATORS = {
    "EG.FEC.RNEW.ZS": "renewable_share_pct",
    "EN.GHG.CO2.PC.CE.AR5": "co2_pc_tons",
    "NV.IND.TOTL.ZS": "industry_pct_gdp",
    **COMMON_INDICATORS,
}

MACRO_FINANCE_INDICATORS = {
    "NE.GDI.TOTL.ZS": "gross_cap_form_pct_gdp",
    "FS.AST.PRVT.GD.ZS": "private_credit_pct_gdp",
    **COMMON_INDICATORS,
}


def _fetch_chunk(iso_chunk: list[str], indicator: str, start_year: int, end_year: int) -> tuple[list[dict[str, Any]], str]:
    joined = ";".join(iso_chunk)
    url = f"https://api.worldbank.org/v2/country/{joined}/indicator/{indicator}?format=json&per_page=1000&date={start_year}:{end_year}"
    headers = {"User-Agent": "tippingtrace-empirical-fetcher/2.1", "Accept-Encoding": "gzip"}
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
                raise RuntimeError(f"Unexpected World Bank API response for {indicator}")
            return payload[1], url
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < 2:
                time.sleep(2.0)
    assert last_err is not None
    raise last_err


def _fetch_indicator(iso_list: list[str], code: str, col_name: str, start_year: int = 1990, end_year: int = 2022) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    urls: list[str] = []
    chunk_size = 15
    for idx in range(0, len(iso_list), chunk_size):
        chunk = iso_list[idx : idx + chunk_size]
        items, url = _fetch_chunk(chunk, code, start_year, end_year)
        urls.append(url)
        for item in items:
            iso = str(item.get("countryiso3code") or "")
            year = int(item["date"])
            val = item.get("value")
            if iso in COUNTRIES:
                rows.append(
                    {
                        "country_iso3": iso,
                        "country_name": str(item.get("country", {}).get("value", iso)),
                        "region_id": REGION_MAP.get(iso, "OTHER"),
                        "year": year,
                        col_name: float(val) if val is not None else float("nan"),
                    }
                )
    return pd.DataFrame(rows), urls


def _build_panel(indicators: dict[str, str], co2_fallback: bool = False) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    merged: pd.DataFrame | None = None
    urls: dict[str, list[str]] = {}
    for code, col in indicators.items():
        df_ind, chunk_urls = _fetch_indicator(COUNTRIES, code, col)
        non_null = int(df_ind[col].notna().sum()) if len(df_ind) else 0
        if co2_fallback and code == "EN.GHG.CO2.PC.CE.AR5" and non_null < 500:
            df_ind, chunk_urls = _fetch_indicator(COUNTRIES, "EN.ATM.CO2E.PC", col)
            code = "EN.ATM.CO2E.PC"
        urls[code] = chunk_urls
        if merged is None:
            merged = df_ind
        else:
            merged = merged.merge(df_ind[["country_iso3", "year", col]], on=["country_iso3", "year"], how="outer")
        print(f"Fetched {code} ({col}): {len(df_ind)} rows, non_null={int(df_ind[col].notna().sum())}")
    assert merged is not None
    merged = merged.sort_values(["country_iso3", "year"]).reset_index(drop=True)
    name_map = merged.dropna(subset=["country_name"]).drop_duplicates("country_iso3").set_index("country_iso3")["country_name"].to_dict()
    merged["country_name"] = merged["country_iso3"].map(lambda c: name_map.get(c, c))
    merged["region_id"] = merged["country_iso3"].map(lambda c: REGION_MAP.get(c, "OTHER"))
    return merged, urls


def main() -> None:
    out_dir = ROOT / "data" / "empirical"
    out_dir.mkdir(parents=True, exist_ok=True)

    energy_df, energy_urls = _build_panel(ENERGY_INDICATORS, co2_fallback=True)
    energy_csv = out_dir / "worldbank_energy_macro_panel.csv"
    energy_df.to_csv(energy_csv, index=False)

    macro_df, macro_urls = _build_panel(MACRO_FINANCE_INDICATORS, co2_fallback=False)
    macro_csv = out_dir / "worldbank_macro_finance_panel.csv"
    macro_df.to_csv(macro_csv, index=False)

    meta = {
        "source": "World Bank Open Data API v2 (World Development Indicators)",
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "energy_panel": {"n_rows": int(len(energy_df)), "n_countries": int(energy_df["country_iso3"].nunique()), "urls": energy_urls},
        "macro_finance_panel": {"n_rows": int(len(macro_df)), "n_countries": int(macro_df["country_iso3"].nunique()), "urls": macro_urls},
    }
    (out_dir / "worldbank_multi_domain_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"energy_rows": len(energy_df), "macro_finance_rows": len(macro_df)}, indent=2))


if __name__ == "__main__":
    main()
