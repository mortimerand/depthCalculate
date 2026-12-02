#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤 1 验收自检：中间文件 ↔ legacy load_data 逐位一致。

这是回归的地基：若本检查不过，后续三引擎 diff 无意义。
用法: python tests/regression_kzk89/check_preprocessing.py
"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from preprocess import run, read_intermediate  # noqa: E402

SEG_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "KZK89(0-15m)_data.csv")
LEGACY_SEGDIFF = os.path.join(ROOT, "legacy", "分段位差法.py")


def load_legacy(mod_path, name):
    spec = importlib.util.spec_from_file_location(name, mod_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    pq = run(SEG_CSV, direction_mode="locked", direction_locked="decrease")
    df, meta = read_intermediate(pq)
    print(f"中间文件: {pq}  ({len(df)} 行)")

    seg = load_legacy(LEGACY_SEGDIFF, "segdiff_legacy")
    df_l = seg.load_data(SEG_CSV)
    t_l = df_l["t"]
    tsec_l = (t_l.astype("int64").values - t_l.astype("int64").values[0]) / 1e9
    d_l = df_l["Displacement"].values.astype(float)

    ok = True
    ok &= len(df_l) == len(df)
    ok &= np.array_equal(tsec_l, df["tsec"].values)
    ok &= np.array_equal(d_l, df["Displacement_raw"].values)
    print(f"行数一致: {len(df_l)==len(df)} | tsec 逐位一致: "
          f"{np.array_equal(tsec_l, df['tsec'].values)} | 位移逐位一致: "
          f"{np.array_equal(d_l, df['Displacement_raw'].values)}")
    print(f"方向(锁定): {meta['feed_direction']} | 量化步长: {meta['quant_step_mm']} mm")
    print(f"缺测: {meta['mask_missing_pct']*100:.3f}% | 野点: {meta['mask_outlier_count']} 个")
    if meta["channels"]["current_all_zero"]:
        print("[注意] 所选电流通道 Current2 全零（占位通道），S0 修复判据将不生效——"
              "与 KZK89 基线行为一致")
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
