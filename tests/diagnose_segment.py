#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分段诊断：定位"某段算出来≈0 / 方向锁定无效"一类问题。

用法:
  python tests/diagnose_segment.py "D:/路径/KZK89(0-15m)_data.csv"
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preprocess.io_loader import load_raw          # noqa: E402
from preprocess.calibrate import calibrate         # noqa: E402
from engines import segdiff                        # noqa: E402


def main():
    path = sys.argv[1]
    print(f"文件: {path}")
    df, info = load_raw(path)
    d = df["Displacement"].astype(float)
    tsec = (df["t"] - df["t"].iloc[0]).dt.total_seconds().values

    print(f"行数={len(df)}  时间格式={info['time_format']}  剔除行={info['n_rows_dropped']}")
    dt = np.diff(tsec)
    pos = dt[dt > 0]
    n_dup = int((dt == 0).sum())
    print(f"时间戳: 重复(Δt=0) {n_dup} 个  dt中位数={np.median(dt):.6f}s  "
          f"dt最小正值={pos.min() if len(pos) else float('nan'):.6f}s  "
          f"时间分辨率示例={df['t'].iloc[0]} | {df['t'].iloc[1]}")
    print(f"位移列 dtype={df['Displacement'].dtype}  缺失={int(d.isna().sum())}")
    print(f"位移 min={np.nanmin(d.values):.4f} max={np.nanmax(d.values):.4f} "
          f"首={d.iloc[0]:.4f} 末={d.iloc[-1]:.4f}")
    dd = np.abs(np.diff(d.values))
    dd = dd[~np.isnan(dd)]
    print(f"|Δd| 中位数={np.median(dd):.6f}  >1mm 的比例={100*np.mean(dd>0.001):.1f}%")
    cal = calibrate(d.values, tsec)
    print(f"量化步长={cal['quant_step_mm']} mm  win_auto={cal['win_auto']}")

    for locked in ("decrease", "increase"):
        dd2 = d.interpolate(method="linear").values
        if locked == "increase":
            dd2 = -dd2
        A = segdiff.auto_params(dd2, tsec)
        slope, _ = segdiff.window_slope(dd2, tsec, A["win"])
        state = (slope < -A["slow_lo"]) & (slope > -A["slow_hi"])
        state[np.isnan(slope)] = False
        runs = segdiff.state_runs(state, tsec, A["min_dur"])
        strokes = segdiff.merge_strokes(dd2, runs, A["eps"])
        total = sum(dd2[a] - dd2[b] for a, b in strokes)
        print(f"[{locked}] win={A['win']} slow_hi={A['slow_hi']*1000:.1f}mm/s "
              f"eps={A['eps']*1000:.0f}mm 候选段={len(runs)} 大段={len(strokes)} "
              f"total={total:.3f} m")


if __name__ == "__main__":
    main()
