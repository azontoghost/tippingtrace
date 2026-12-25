"""Canonical Apache Parquet contract, Stata bridge, and provenance manifest ledger."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "1.0.0"

_DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[3] / "schemas" / "contract.json"


def load_contract(contract_path: str | Path | None = None) -> dict[str, Any]:
    """Load the canonical JSON schema contract."""
    path = Path(contract_path) if contract_path else _DEFAULT_CONTRACT_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_run_id(
    payload: pd.DataFrame | bytes | str | Path,
    config: dict[str, Any] | None = None,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 run_id (first 16 hex chars) from data and config."""
    hasher = hashlib.sha256()
    hasher.update(schema_version.encode("utf-8"))
    if isinstance(payload, pd.DataFrame):
        # Canonicalize column order and values deterministically without run_id self-reference
        df_canon = payload.drop(columns=[c for c in ("run_id",) if c in payload.columns]).copy()
        df_canon = df_canon.reindex(sorted(df_canon.columns), axis=1)
        row_hashes = pd.util.hash_pandas_object(df_canon, index=False).to_numpy(dtype=np.uint64)
        hasher.update(",".join(df_canon.columns).encode("utf-8"))
        hasher.update(row_hashes.tobytes())
    elif isinstance(payload, Path):
        hasher.update(_sha256_file(payload).encode("utf-8"))
    elif isinstance(payload, str):
        hasher.update(payload.encode("utf-8"))
    else:
        hasher.update(payload)

    cfg_str = json.dumps(config or {}, sort_keys=True, default=str)
    hasher.update(cfg_str.encode("utf-8"))
    return hasher.hexdigest()[:16]


def _coerce_contract_df(df: pd.DataFrame, artifact_type: str, contract: dict[str, Any]) -> pd.DataFrame:
    spec = contract["artifacts"][artifact_type]
    req_cols = spec["required_columns"]
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Artifact '{artifact_type}' missing required columns: {missing_cols}")

    out = df.copy()
    for col, dtype_name in req_cols.items():
        if dtype_name == "string":
            out[col] = out[col].astype(str)
        elif dtype_name == "int64":
            out[col] = pd.to_numeric(out[col], errors="raise").astype("int64")
        elif dtype_name == "int8":
            out[col] = pd.to_numeric(out[col], errors="raise").astype("int8")
        elif dtype_name == "float64":
            out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
        else:
            raise ValueError(f"Unsupported contract dtype '{dtype_name}' for {col}")

    pkeys = spec.get("primary_keys", [])
    if pkeys:
        if out[pkeys].isna().any().any():
            raise ValueError(f"Artifact '{artifact_type}' has null values in primary keys {pkeys}")
        if out.duplicated(subset=pkeys).any():
            raise ValueError(f"Artifact '{artifact_type}' has duplicate primary keys {pkeys}")
    return out


def validate_contract_df(
    df: pd.DataFrame,
    artifact_type: str,
    contract_path: str | Path | None = None,
) -> pd.DataFrame:
    """Validate and type-coerce a DataFrame against the canonical Parquet contract."""
    contract = load_contract(contract_path)
    if artifact_type not in contract["artifacts"]:
        raise KeyError(f"Unknown artifact_type '{artifact_type}'")
    return _coerce_contract_df(df, artifact_type, contract)


def _prepare_stata_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitize DataFrame types for Stata 118 (.dta) lossless handoff."""
    stata_df = df.copy()
    for col in stata_df.columns:
        if pd.api.types.is_bool_dtype(stata_df[col]):
            stata_df[col] = stata_df[col].astype("int8")
        elif pd.api.types.is_integer_dtype(stata_df[col]):
            stata_df[col] = stata_df[col].astype("int64")
        elif pd.api.types.is_float_dtype(stata_df[col]):
            stata_df[col] = stata_df[col].astype("float64")
        else:
            stata_df[col] = stata_df[col].fillna("").astype(str)
    return stata_df


def write_contract_parquet(
    df: pd.DataFrame,
    path: str | Path,
    artifact_type: str,
    metadata: dict[str, Any] | None = None,
    write_stata_bridge: bool = True,
    manifest_path: str | Path | None = None,
    contract_path: str | Path | None = None,
) -> tuple[Path, Path | None]:
    """Validate, embed Arrow metadata, write Parquet, and optionally emit Stata .dta bridge."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    contract = load_contract(contract_path)
    validated = validate_contract_df(df, artifact_type, contract_path=contract_path)

    meta = dict(metadata or {})
    meta.setdefault("schema_version", SCHEMA_VERSION)
    if "run_id" not in meta:
        meta["run_id"] = str(validated["run_id"].iloc[0]) if len(validated) else compute_run_id(b"empty")
    if artifact_type == "panel_compound":
        meta.setdefault("crs", "EPSG:4326")
        meta.setdefault("spatial_scale", "unit")
        meta.setdefault("temporal_cadence", "annual")

    req_meta = contract["artifacts"][artifact_type].get("required_metadata", [])
    missing_meta = [k for k in req_meta if k not in meta]
    if missing_meta:
        raise ValueError(f"Artifact '{artifact_type}' missing required metadata keys: {missing_meta}")

    table = pa.Table.from_pandas(validated, preserve_index=False)
    existing_meta = dict(table.schema.metadata or {})
    for k, v in meta.items():
        existing_meta[f"tippingtrace:{k}".encode("utf-8")] = str(v).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)
    pq.write_table(table, out_path, compression="snappy")

    dta_path: Path | None = None
    if write_stata_bridge:
        dta_path = out_path.with_suffix(".dta")
        stata_df = _prepare_stata_df(validated)
        stata_df.to_stata(dta_path, write_index=False, version=118)

    if manifest_path is not None:
        ledger = InvariantLedger.load_or_create(
            manifest_path=manifest_path,
            run_id=str(meta["run_id"]),
        )
        ledger.register_artifact(artifact_type, out_path, len(validated), bridge_path=dta_path)
        ledger.save()

    return out_path, dta_path


def read_contract_parquet(
    path: str | Path,
    artifact_type: str,
    contract_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read and validate a Parquet artifact and extract tippingtrace schema metadata."""
    in_path = Path(path)
    table = pq.read_table(in_path)
    raw_meta = table.schema.metadata or {}
    meta: dict[str, str] = {}
    for k, v in raw_meta.items():
        ks = k.decode("utf-8")
        if ks.startswith("tippingtrace:"):
            meta[ks.split("tippingtrace:", 1)[1]] = v.decode("utf-8")

    df = table.to_pandas()
    validated = validate_contract_df(df, artifact_type, contract_path=contract_path)

    contract = load_contract(contract_path)
    req_meta = contract["artifacts"][artifact_type].get("required_metadata", [])
    missing_meta = [k for k in req_meta if k not in meta]
    if missing_meta:
        raise ValueError(f"Parquet file '{in_path}' missing contract metadata: {missing_meta}")
    return validated, meta


class InvariantLedger:
    """Machine-auditable provenance and invariant ledger (manifest.json)."""

    def __init__(
        self,
        manifest_path: str | Path,
        run_id: str,
        random_seed: int = 2026,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.data: dict[str, Any] = {
            "run_id": run_id,
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "languages_executed": ["python"],
            "package_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyarrow": pa.__version__,
            },
            "random_seed": int(random_seed),
            "artifacts": {},
            "invariants": {},
            "command_log": [],
        }

    @classmethod
    def load_or_create(
        cls,
        manifest_path: str | Path,
        run_id: str,
        random_seed: int = 2026,
    ) -> "InvariantLedger":
        p = Path(manifest_path)
        obj = cls(p, run_id=run_id, random_seed=random_seed)
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if existing.get("run_id") == run_id:
                obj.data = existing
                if "python" not in obj.data.get("languages_executed", []):
                    obj.data.setdefault("languages_executed", []).append("python")
        return obj

    def register_artifact(
        self,
        name: str,
        path: str | Path,
        n_rows: int,
        bridge_path: str | Path | None = None,
    ) -> None:
        p = Path(path)
        entry: dict[str, Any] = {
            "path": str(p),
            "sha256": _sha256_file(p),
            "n_rows": int(n_rows),
        }
        if bridge_path is not None and Path(bridge_path).exists():
            bp = Path(bridge_path)
            entry["stata_bridge_path"] = str(bp)
            entry["stata_bridge_sha256"] = _sha256_file(bp)
        self.data["artifacts"][name] = entry

    def record_invariant(
        self,
        name: str,
        passed: bool,
        max_residual: float,
        tolerance: float,
        details: str = "",
    ) -> None:
        self.data["invariants"][name] = {
            "passed": bool(passed),
            "max_residual": float(max_residual),
            "tolerance": float(tolerance),
            "details": details,
        }

    def log_command(self, command: str, language: str = "python") -> None:
        if language not in self.data["languages_executed"]:
            self.data["languages_executed"].append(language)
        self.data["command_log"].append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "language": language,
                "command": command,
            }
        )

    def save(self) -> Path:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2, sort_keys=True)
        return self.manifest_path

    def verify_artifacts(self) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for name, info in self.data.get("artifacts", {}).items():
            p = Path(info["path"])
            results[name] = p.exists() and (_sha256_file(p) == info["sha256"])
        return results
