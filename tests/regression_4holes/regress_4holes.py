#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4 孔 23 段恒等回归（v1.12.2 起；v1.14 基线）：改代码后验证结算路径零变化。

比对新管道在三干净孔（KZK89 13 段 / KZK43 9 段 / KZK48 1 段）上
逐段三引擎孔深与基线 CSV 的恒等性（容差 0.001 m），并复核
JJDQXZK02 两段的工况标识指纹（分段/孔级档位 + 嫌疑进尺 + 转速比）。

用法:
    python tests/regression_4holes/regress_4holes.py <数据根目录>

数据根目录布局（原始分段 CSV 不在 zip 内，须另行提供）:
    <根目录>/KZK89/KZK89(0-15m)_data.csv ...
    <根目录>/KZK43/KZK43(45.8-64.4m)_data.csv ...
    <根目录>/KZK48/KZK48(61-69m)_data.csv
    <根目录>/JJDQXZK02/JJDQXZK02(16-22.5m)_data.csv ...

门禁: 退出码 0 = 全部恒等；非 0 = 存在偏离，先查 diff 再合入。
注意: 本回归冻结 v1.14 输出（位差法 fused 融合口径，14 段较 v1.12.1
有意变更 ≤0.211 m；JJD 位差法孔深随 _seg_review_fallback 退役变更；
锚点/EDF 与 v1.12.1 恒等）。有意变更口径时须先更新基线 CSV 并在
README 变更说明中声明。
"""

import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from preprocess import run as preprocess_run, read_intermediate
from engines import compute_all
from outputs.flagger import segment_verdict, PRINCIPAL, hole_verdict

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 0.001

CLEAN_HOLES = ["KZK89", "KZK43", "KZK48"]
METHODS = ["分段位差法", "锚点带宽法", "多参数EDF修复版"]


def run_one(path):
    pq = preprocess_run(path, direction_mode="auto", direction_locked="decrease")
    df, meta = read_intermediate(pq)
    os.remove(pq)
    results = compute_all(df, meta)
    return results, meta


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    data_root = os.path.abspath(sys.argv[1])
    fails = []

    # ---- 1) 干净孔 23 段: 三引擎孔深恒等 ----
    base = pd.read_csv(os.path.join(HERE, "基线_4孔23段_v1.14.csv"))
    for hole in CLEAN_HOLES:
        hdir = os.path.join(data_root, hole)
        if not os.path.isdir(hdir):
            print(f"!! 缺孔目录 {hdir}")
            fails.append(f"missing {hole}")
            continue
        for f in sorted(os.listdir(hdir)):
            if not f.lower().endswith("_data.csv"):
                continue
            m = re.search(r"\((\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)m\)", f)
            if not m:
                continue
            seg_label = f"{float(m.group(1)):g}-{float(m.group(2)):g}m"
            row = base[(base["孔号"] == hole) & (base["孔段"] == seg_label)]
            if row.empty:
                print(f"?? 基线无此孔段 {hole} {seg_label}（新增段？先更新基线）")
                fails.append(f"baseline missing {hole} {seg_label}")
                continue
            results, meta = run_one(os.path.join(hdir, f))
            for meth in METHODS:
                got = results[meth].total
                expect = row.iloc[0][meth]
                if pd.isna(expect) and got is None:
                    continue
                if got is None or abs(got - expect) > TOL:
                    fails.append(f"{hole} {seg_label} {meth}: got={got} expect={expect}")
                    print(f"✗ {hole} {seg_label} {meth}: got={got} expect={expect}")
                else:
                    print(f"✓ {hole} {seg_label} {meth} = {got:.3f}")
            del results, meta

    # ---- 2) JJDQXZK02 工况标识指纹 ----
    jj_dir = os.path.join(data_root, "JJDQXZK02")
    jj_base_path = os.path.join(HERE, "基线_JJDQXZK02_工况指纹_v1.14.csv")
    if os.path.isdir(jj_dir) and os.path.exists(jj_base_path):
        jj_base = pd.read_csv(jj_base_path)
        seg_results = []
        for f in sorted(os.listdir(jj_dir)):
            if f.lower().endswith("_data.csv"):
                results, meta = run_one(os.path.join(jj_dir, f))
                seg_results.append({"file": f, "meta": meta, "results": results})
        hv = hole_verdict(seg_results)
        if hv["verdict"] != "可疑":
            fails.append(f"JJDQXZK02 孔级标识: got={hv['verdict']} expect=可疑")
            print(f"✗ JJDQXZK02 孔级标识: got={hv['verdict']} expect=可疑")
        else:
            print("✓ JJDQXZK02 孔级标识 = 可疑")
        for seg in seg_results:
            m = seg["meta"]
            seg_label = f"{m['segment_a']:g}-{m['segment_b']:g}m"
            v, ev, _ = segment_verdict(seg["results"])
            row = jj_base[jj_base["孔段"] == seg_label]
            expect_v = row.iloc[0]["分段工况标识"] if not row.empty else None
            if v != expect_v:
                fails.append(f"JJDQXZK02 {seg_label} 分段标识: got={v} expect={expect_v}")
                print(f"✗ JJDQXZK02 {seg_label}: got={v} expect={expect_v}")
            else:
                print(f"✓ JJDQXZK02 {seg_label} 分段标识 = {v}")
            for meth, txt in ev.items():
                mm = re.search(r"嫌疑进尺 ([\d.]+) m", txt)
                if mm and not row.empty:
                    got_s = float(mm.group(1))
                    expect_s = row.iloc[0][f"{meth}嫌疑进尺(m)"]
                    if abs(got_s - expect_s) > 0.01:
                        fails.append(f"JJDQXZK02 {seg_label} {meth}嫌疑进尺: {got_s} vs {expect_s}")
                        print(f"✗ JJDQXZK02 {seg_label} {meth}嫌疑进尺: got={got_s} expect={expect_s}")
    else:
        print("!! 未提供 JJDQXZK02 数据，工况指纹回归跳过")

    print(f"\n{'='*50}\n回归结果: {'PASS' if not fails else f'FAIL ({len(fails)} 处偏离)'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
