#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤 2/3 回归验证：新管线 vs legacy 直跑（KZK89 0-15m 段）。

比对应基线更严：不只看基线对照表的 0.001 精度值，而是与三个 legacy 脚本
在本机直跑的 stdout 主输出及 --seg 段清单逐值 diff。

口径说明（README v1.3 起）：本脚本验证的是「引擎实现与 legacy 等价」，
因此位差法显式关闭段平均速度复审（seg_v_max=False，legacy 口径 16.463）；
开启复审的验收以对照表偏差为准（15.179），不在本脚本范围。
锚点法/EDF 无复审机制，不受该覆写影响。

用法: python tests/regression_kzk89/regress_0_15m.py
依赖: legacy/ 下三个原始脚本；运行约数分钟。
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from preprocess import run, read_intermediate  # noqa: E402
from engines import compute_all  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEG_CSV = os.path.join(HERE, "KZK89(0-15m)_data.csv")
LEGACY = os.path.join(ROOT, "legacy")
TOL = 0.001

METHODS = [
    # (legacy脚本, 主输出正则, --seg 清单后缀, 新管线方法名)
    ("分段位差法.py", r"有效钻进给进量\(大段净值累加\):\s*([\d.]+)\s*m",
     "_钻进大段清单.csv", "分段位差法"),
    ("锚点带宽累计法.py", r"有效钻进给进量\s*:\s*([\d.]+)\s*m\s*← 主输出",
     "_自动行程统计.csv", "锚点带宽法"),
    ("多参数EDF法_通道修复版.py", r"有效进尺 Σ\(Ls-Le\)\s*=\s*([\d.]+)\s*m",
     "_循环清单.csv", "多参数EDF修复版"),
]


def run_legacy(script, regex, seg_suffix):
    # 注意：legacy 脚本用 rsplit("/",1) 取输出文件名，Windows 反斜杠路径
    # 切不开 → 段清单实际写在数据文件旁边（与 SEG_CSV 同目录），而非 cwd。
    seg_path = SEG_CSV[:-4] + seg_suffix if SEG_CSV.lower().endswith(".csv") \
        else SEG_CSV + seg_suffix
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, os.path.join(LEGACY, script), SEG_CSV, "--seg"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=td)
        m = re.search(regex, r.stdout + r.stderr)
        if not m:
            raise RuntimeError(f"{script} 主输出解析失败:\n{r.stdout[-500:]}{r.stderr[-500:]}")
        if not os.path.exists(seg_path):
            # 兼容Linux风格路径（rsplit能切开时写在 cwd）
            alt = os.path.join(td, os.path.basename(seg_path))
            seg_path = alt if os.path.exists(alt) else seg_path
        seg = pd.read_csv(seg_path)
    if os.path.exists(seg_path):          # 读完清理，避免污染回归目录
        os.remove(seg_path)
    return float(m.group(1)), seg


def segments_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if a.shape != b.shape:
        return False
    num_cols = {"时长s", "段进尺m", "进尺m", "净值m", "起点位移m", "终点位移m"}
    for col in a.columns:
        va, vb = a[col].values, b[col].values
        if col in num_cols:
            if not np.allclose(va.astype(float), vb.astype(float), atol=1e-9, equal_nan=True):
                return False
        elif not (va.astype(str) == vb.astype(str)).all():
            return False
    return True


def main():
    pq = run(SEG_CSV, direction_mode="locked", direction_locked="decrease")
    df, meta = read_intermediate(pq)
    # 位差法显式关闭段平均速度复审（legacy 口径），验证引擎实现与 legacy 等价
    results = compute_all(df, meta, overrides={"分段位差法": {"seg_v_max": False}})

    ok_all = True
    for script, regex, seg_suffix, name in METHODS:
        leg_total, leg_seg = run_legacy(script, regex, seg_suffix)
        new = results[name]
        ok_total = new.total is not None and abs(new.total - leg_total) < TOL
        ok_seg = new.segments is not None and segments_equal(leg_seg, new.segments)
        ok = ok_total and ok_seg
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: "
              f"legacy={leg_total:.3f} 新={new.total:.3f} (Δ={new.total-leg_total:+.6f}) | "
              f"段清单 {leg_seg.shape} vs {new.segments.shape} "
              f"{'一致' if ok_seg else '不一致'}")

    print("\n回归验证 " + ("全部通过 (步骤 2/3 完成)" if ok_all else "未通过，禁止继续"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
