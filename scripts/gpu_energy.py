"""GPU energy of a run, from an nvidia-smi power log. Board power only: the CPU and the rest of the computer are not
measured.

Log the power once a second while the run goes, in a second terminal (stop it with Ctrl+C when the run ends):
  nvidia-smi --query-gpu=timestamp,power.draw --format=csv,noheader,nounits -l 1 > work/gpu_power.csv
Then:
  python scripts/gpu_energy.py work/gpu_power.csv --memes 1000

Energy is the trapezoidal integral of power over the samples between --start and --end (by default the whole log).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_power_log(path: Path) -> pd.DataFrame:
    """Time and power of every sample; a header line, if any, is skipped."""
    p = pd.read_csv(path, header=None, usecols=[0, 1], names=["timestamp", "power_w"], skipinitialspace=True)
    p = p[pd.to_numeric(p.power_w, errors="coerce").notna()].copy()
    p["t"] = pd.to_datetime(p.timestamp.str.strip(), format="%Y/%m/%d %H:%M:%S.%f")
    p["power_w"] = p.power_w.astype(float)
    return p.reset_index(drop=True)


def energy(p: pd.DataFrame, start=None, end=None) -> dict:
    t0 = p.t.iloc[0] if start is None else pd.Timestamp(start)
    t1 = p.t.iloc[-1] if end is None else pd.Timestamp(end)
    s = p[(p.t >= t0) & (p.t <= t1)]
    if len(s) < 2:
        raise SystemExit("fewer than two power samples between start and end")
    secs = (s.t - s.t.iloc[0]).dt.total_seconds().to_numpy()
    return {"seconds": (t1 - t0).total_seconds(), "samples": len(s), "mean power W": float(s.power_w.mean()),
            "energy Wh": float(np.trapezoid(s.power_w.to_numpy(), secs)) / 3600}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path, help="nvidia-smi log: timestamp, power in W")
    ap.add_argument("--start", help="first time to count, as in the log (default: the first sample)")
    ap.add_argument("--end", help="last time to count (default: the last sample)")
    ap.add_argument("--memes", type=int, help="memes the run processed, for figures per meme")
    a = ap.parse_args()
    r = energy(read_power_log(a.log), a.start, a.end)
    print(f"{r['seconds']:.0f} s, {r['samples']} samples, mean {r['mean power W']:.1f} W, {r['energy Wh']:.2f} Wh")
    if a.memes:
        print(f"per meme: {r['seconds'] / a.memes:.2f} s, {r['energy Wh'] / a.memes:.4f} Wh")


if __name__ == "__main__":
    main()
