from __future__ import annotations
import json, hashlib, platform, datetime as dt
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
import numpy as np
import joblib
import sklearn

def compute_dataframe_hash(df: pd.DataFrame,
                           cols: Optional[list[str]] = None,
                           n_sample: int = 5000,
                           seed: int = 42) -> str:
    work = df if cols is None else df[cols].copy()
    if len(work) > n_sample:
        work = work.sample(n=min(n_sample, len(work)), random_state=seed)
    raw = work.to_csv(index=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_clustering_package(base_dir: str | Path,
                            model,
                            labels: pd.Series,
                            profile: pd.DataFrame,
                            metadata: Dict[str, Any]):
    base = ensure_dir(base_dir)
    joblib.dump(model, base / "model.pkl")
    labels.to_frame("cluster").to_csv(base / "cluster_assignments.csv")
    profile.to_csv(base / "profile.csv")
    with open(base / "metadata.json","w",encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

def load_clustering_model(base_dir: str | Path):
    base = Path(base_dir)
    model = joblib.load(base / "model.pkl")
    with open(base / "metadata.json","r",encoding="utf-8") as f:
        meta = json.load(f)
    labels = pd.read_csv(base / "cluster_assignments.csv", index_col=0)
    profile = pd.read_csv(base / "profile.csv", index_col=0)
    return model, meta, labels, profile

def build_metadata(model_type: str,
                   version: str,
                   snapshot_date: str,
                   params: Dict[str, Any],
                   metrics: Dict[str, Any],
                   data_hash: str,
                   row_count: int,
                   note: str = "") -> Dict[str, Any]:
    return {
        "model_type": model_type,
        "version": version,
        "created_at": dt.datetime.utcnow().isoformat(timespec="seconds")+"Z",
        "library_versions": {
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "python": platform.python_version()
        },
        "snapshot_date": snapshot_date,
        "params": params,
        "metrics": metrics,
        "data_fingerprint": data_hash,
        "row_count": row_count,
        "note": note
    }