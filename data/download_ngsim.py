"""
CausalTraj-Guard -- real NGSIM trajectory downloader.

Authors: Faysal A. Chowdhoury and Lu Sun
         Department of Civil Engineering Technology, Environmental Management
         and Safety, Rochester Institute of Technology, Rochester, NY, USA

Fetches real vehicle trajectories from the U.S. DOT ITS DataHub NGSIM
dataset (Socrata resource 8ect-6jqj, data.transportation.gov) for two
corridors and writes them to data/raw/.  Every file is schema-validated and
recorded in data/MANIFEST.json with its SHA-256 hash, row count, query, and
global-time window.  No synthetic trajectories are ever produced here.

Windows (global_time, ms since epoch):
  us101_p1 : first 21 min of US-101 (07:50-08:11 local)
             -> chronological train / calibration / test blocks
  i80_p3   : 7 min of I-80 period 3 (17:15-17:30 local, congested
             stop-and-go) -> zero-shot cross-corridor test
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
MANIFEST = ROOT / "MANIFEST.json"

ENDPOINTS = [
    "https://data.transportation.gov/resource/8ect-6jqj.csv",
    # Socrata mirrors the same resource under the API "views" path.
    "https://data.transportation.gov/api/views/8ect-6jqj/rows.csv",
]
COLUMNS = [
    "vehicle_id", "frame_id", "global_time", "local_x", "local_y",
    "v_length", "v_width", "v_class", "v_vel", "v_acc", "lane_id",
    "preceding", "following", "space_headway", "time_headway", "location",
]
REQUIRED = {"vehicle_id", "frame_id", "global_time", "local_x", "local_y",
            "v_vel", "v_acc", "lane_id", "preceding", "following",
            "space_headway", "time_headway"}

US101_T0 = 1118846979700
I80_P3_T0 = 1113437667500
WINDOWS = {
    "us101_p1": dict(location="us-101", t0=US101_T0, t1=US101_T0 + 21 * 60_000),
    "i80_p3": dict(location="i-80", t0=I80_P3_T0 + 60_000,
                   t1=I80_P3_T0 + 8 * 60_000),
}
PAGE = 50_000


def _fetch_page(where: str, offset: int) -> pd.DataFrame:
    params = {
        "$select": ",".join(COLUMNS),
        "$where": where,
        "$order": "global_time,vehicle_id",
        "$limit": PAGE,
        "$offset": offset,
    }
    last_err = None
    for url in ENDPOINTS[:1]:  # the views endpoint ignores SoQL; kept for docs
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, timeout=300)
                r.raise_for_status()
                return pd.read_csv(io.StringIO(r.text))
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"all endpoints failed: {last_err}")


def _fetch_window(location: str, t0: int, t1: int) -> pd.DataFrame:
    """Keyset paging: one global_time window per request (no deep offsets)."""
    where = (f"location='{location}' AND global_time >= {t0} "
             f"AND global_time < {t1}")
    df = _fetch_page(where, 0)
    if len(df) >= PAGE:  # window too dense -> split it
        mid = (t0 + t1) // 2
        return pd.concat([_fetch_window(location, t0, mid),
                          _fetch_window(location, mid, t1)], ignore_index=True)
    return df


def download(name: str, spec: dict) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{name}.csv"
    where = (f"location='{spec['location']}' AND global_time >= {spec['t0']} "
             f"AND global_time < {spec['t1']}")
    if not out.exists():
        from concurrent.futures import ThreadPoolExecutor
        step = 20_000  # 20 s windows
        wins = [(t, min(t + step, spec["t1"])) for t in range(spec["t0"], spec["t1"], step)]
        with ThreadPoolExecutor(6) as ex:
            parts = list(ex.map(lambda w: _fetch_window(spec["location"], *w), wins))
        print(f"  {name}: {len(wins)} windows, {sum(map(len, parts)):,} rows", flush=True)
        df = pd.concat(parts, ignore_index=True)
        missing = REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"schema validation failed, missing {missing}")
        df.to_csv(out, index=False)
    df = pd.read_csv(out)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"schema validation failed, missing {missing}")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    n_dup = int(df.duplicated(["vehicle_id", "global_time"]).sum())
    return {
        "file": f"raw/{out.name}",
        "source": ENDPOINTS[0],
        "dataset": "USDOT ITS DataHub - Next Generation Simulation (NGSIM) "
                   "Vehicle Trajectories and Supporting Data (8ect-6jqj)",
        "soql_where": where,
        "location": spec["location"],
        "global_time_window_ms": [spec["t0"], spec["t1"]],
        "rows": int(len(df)),
        "duplicate_vehicle_time_rows": n_dup,
        "unique_vehicles": int(df["vehicle_id"].nunique()),
        "frames": int(df["global_time"].nunique()),
        "sha256": sha,
        "columns": list(df.columns),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(WINDOWS))
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for name in args.only:
        print(f"[download] {name}", flush=True)
        manifest[name] = download(name, WINDOWS[name])
        print(json.dumps(manifest[name], indent=1), flush=True)
    manifest["_note"] = ("Real NGSIM trajectories (feet, ft/s, ft/s^2 in raw "
                         "files). Converted to SI in src/data/ngsim.py. "
                         "I-24 MOTION and highD require registration and are "
                         "not fetched.")
    MANIFEST.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    sys.exit(main())
