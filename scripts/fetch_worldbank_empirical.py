"""Fetch open World Bank WDI climate-economy & agricultural panel data (1990-2023)."""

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

INDICATORS = {
    "AG.YLD.CREL.KG": "cereal_yield_kg_ha",
    "NY.GDP.PCAP.KD": "gdp_pc_const2015",
    "FP.CPI.TOTL.ZG": "cpi_inflation_pct",
    "NV.AGR.TOTL.KD.ZG": "ag_va_growth_pct",
    "NE.TRD.GNFS.ZS": "trade_pct_gdp",
    "AG.PRD.CROP.XD": "crop_prod_index",
}


def _fetch_chunk(iso_chunk: list[str], indicator: str, start_year: int, end_year: int) -> tuple[list[dict[str, Any]], str]:
    joined = ";".join(iso_chunk)
    url = f"https://api.worldbank.org/v2/country/{joined}/indicator/{indicator}?format=json&per_page=1000&date={start_year}:{end_year}"
    headers = {
        "User-Agent": "tippingtrace-empirical-fetcher/1.1",
        "Accept-Encoding": "gzip",
    }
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


def fetch_indicator(iso_list: list[str], indicator: str, start_year: int = 1990, end_year: int = 2023) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    urls: list[str] = []
    col_name = INDICATORS[indicator]
    chunk_size = 15
    for idx in range(0, len(iso_list), chunk_size):
        chunk = iso_list[idx : idx + chunk_size]
        items, url = _fetch_chunk(chunk, indicator, start_year, end_year)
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


def main() -> None:
    out_dir = ROOT / "data" / "empirical"
    out_dir.mkdir(parents=True, exist_ok=True)

    merged: pd.DataFrame | None = None
    urls: dict[str, list[str]] = {}
    for code, col in INDICATORS.items():
        df_ind, chunk_urls = fetch_indicator(COUNTRIES, code)
        urls[code] = chunk_urls
        if merged is None:
            merged = df_ind
        else:
            merged = merged.merge(
                df_ind[["country_iso3", "year", col]],
                on=["country_iso3", "year"],
                how="outer",
            )
        print(f"Fetched {code} ({col}): {len(df_ind)} rows")

    assert merged is not None
    merged = merged.sort_values(["country_iso3", "year"]).reset_index(drop=True)
    name_map = merged.dropna(subset=["country_name"]).drop_duplicates("country_iso3").set_index("country_iso3")["country_name"].to_dict()
    merged["country_name"] = merged["country_iso3"].map(lambda c: name_map.get(c, c))
    merged["region_id"] = merged["country_iso3"].map(lambda c: REGION_MAP.get(c, "OTHER"))

    csv_path = out_dir / "worldbank_climate_ag_panel.csv"
    merged.to_csv(csv_path, index=False)

    meta = {
        "source": "World Bank Open Data API v2 (World Development Indicators)",
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "n_countries": int(merged["country_iso3"].nunique()),
        "year_min": int(merged["year"].min()),
        "year_max": int(merged["year"].max()),
        "n_rows": int(len(merged)),
        "indicators": INDICATORS,
        "urls": urls,
    }
    meta_path = out_dir / "worldbank_source_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved empirical panel ({len(merged)} rows) to {csv_path}")


if __name__ == "__main__":
    main()
