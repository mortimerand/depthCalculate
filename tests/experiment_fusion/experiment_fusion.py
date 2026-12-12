# -*- coding: utf-8 -*-
"""位差法融合（复审删除 vs legacy 保留）离线实验。

背景：v1.3 起 segdiff 默认开启"段平均速度复审"（seg_v_max auto），按速度分布
双峰谷剔除疑快落/滑移大段。用户提出融合思路：若两种口径差异不超过实质阈值，
则不进行基于速度分布的删除（保留 legacy）；差异显著时需证据充分（双峰清晰 +
锚点法背书复审口径）才删除。

本脚本对每个孔段单次调用 segdiff.compute(collect_diag=True)，从诊断旁路同时
取得两口径（复审前全集 = legacy；判决=计入 = 复审版），并计算锚点/EDF 结算值
作背书参照，评估决策表各变体。离线实验，不进结算与回归路径。

用法：
    python tests/experiment_fusion/experiment_fusion.py <数据根目录> [--out 目录]
        [--mat-pct 3.0] [--mat-abs 0.05]

输出：
    融合实验_分段明细.csv   每段一行：两口径/差异/双峰证据/锚点背书/各变体判决
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from preprocess import run as preprocess_run, read_intermediate  # noqa: E402
from engines import segdiff, anchor, edf  # noqa: E402

CLEAN_HOLES = ["KZK89", "KZK43", "KZK48"]
SUSPECT_HOLES = ["JJDQXZK02"]

# 覆盖可信区间：legacy/名义 落在此区间外时，标称段长不可作真值（文件覆盖假象）
COVER_LO, COVER_HI = 0.7, 1.5


def bimod_strength(svm: dict):
    """双峰分离强度：1 - 谷计数/较矮峰计数；非双峰返回 None。越大分离越干净。"""
    hist = svm.get("hist")
    if not svm.get("bimodal") or not hist:
        return None
    hc = np.asarray(hist["counts"], dtype=float)
    peaks = hist.get("peaks") or []
    vi = hist.get("valley_idx")
    if len(peaks) < 2 or vi is None:
        return None
    p0, p1 = peaks[0], peaks[1]
    denom = min(hc[p0], hc[p1])
    if denom <= 0:
        return None
    return float(1.0 - hc[vi] / denom)


def segment_record(csv_path: str, tmp_dir: str) -> dict:
    pq = preprocess_run(csv_path,
                        out_path=os.path.join(tmp_dir, "exp.parquet"),
                        direction_mode="auto", direction_locked="decrease")
    df, meta = read_intermediate(pq)
    res = segdiff.compute(df, meta, collect_diag=True)
    st = pd.DataFrame(res.diag["strokes"])
    svm = res.diag["seg_v_max"]

    legacy_m = float(st["净进尺m"].sum())
    review_m = float(st.loc[st["判决"] == "计入", "净进尺m"].sum())
    anchor_m = float(anchor.compute(df, meta).total)
    edf_m = float(edf.compute(df, meta).total)

    nominal = float(meta.get("segment_b", np.nan) - meta.get("segment_a", np.nan))
    return {
        "孔号": meta.get("hole_id"), "孔段": f"{meta.get('segment_a'):g}-{meta.get('segment_b'):g}",
        "名义m": nominal,
        "legacy_m": legacy_m, "复审_m": review_m,
        "删除_m": legacy_m - review_m,
        "大段数": len(st), "剔除段数": int((st["判决"] == "剔除").sum()),
        "门限mm_s": svm.get("thr_mm_s"), "门限模式": svm.get("mode"),
        "双峰": bool(svm.get("bimodal")),
        "谷门限mm_s": svm.get("thr_valley"), "Tukey门限mm_s": svm.get("thr_box"),
        "双峰强度": bimod_strength(svm),
        "锚点_m": anchor_m, "EDF_m": edf_m,
    }


def decide(r: pd.Series, mat_pct: float, mat_abs: float) -> dict:
    """决策表各变体判决。返回 {变体: 'legacy'|'review'}。"""
    mat = max(mat_pct / 100.0 * r["legacy_m"], mat_abs)
    material = r["删除_m"] > mat
    # 锚点背书：锚点更靠近哪一口径（等距时不背书任何一方）
    d_rev = abs(r["锚点_m"] - r["复审_m"])
    d_leg = abs(r["锚点_m"] - r["legacy_m"])
    endorse_review = d_rev < d_leg
    bim = bool(r["双峰"])
    return {
        "实质差异": material,
        "锚点背书复审": endorse_review,
        "V0_恒legacy": "legacy",
        "V1_恒复审": "review",
        # V2 融合-全证据：差异实质 且 双峰 且 锚点背书复审 → 删；否则留
        "V2_融合全证据": "review" if (material and bim and endorse_review) else "legacy",
        # V3 融合-无锚点：差异实质 且 双峰 → 删
        "V3_融合无锚点": "review" if (material and bim) else "legacy",
        # V4 融合-无双峰：差异实质 且 锚点背书复审 → 删
        "V4_融合无双峰": "review" if (material and endorse_review) else "legacy",
    }


VARIANTS = ["V0_恒legacy", "V1_恒复审", "V2_融合全证据", "V3_融合无锚点", "V4_融合无双峰"]


def main():
    ap = argparse.ArgumentParser(description="位差法融合离线实验")
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mat-pct", type=float, default=3.0, help="实质差异阈值：legacy 的百分比")
    ap.add_argument("--mat-abs", type=float, default=0.05, help="实质差异阈值：绝对米数")
    args = ap.parse_args()
    out_dir = args.out or os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for hole in sorted(os.listdir(args.root)):
        hdir = os.path.join(args.root, hole)
        if not os.path.isdir(hdir):
            continue
        for fn in sorted(os.listdir(hdir)):
            if not fn.endswith(".csv"):
                continue
            print(f"处理 {hole}/{fn} ...", flush=True)
            with tempfile.TemporaryDirectory() as td:
                rec = segment_record(os.path.join(hdir, fn), td)
            rows.append(rec)

    df = pd.DataFrame(rows)
    decisions = df.apply(lambda r: decide(r, args.mat_pct, args.mat_abs), axis=1,
                         result_type="expand")
    df = pd.concat([df, decisions], axis=1)

    # 覆盖可信标记（仅用于误差评估子集；疑似孔单独看）
    ratio = df["legacy_m"] / df["名义m"].replace(0, np.nan)
    df["冗余度_legacy"] = ratio.round(3)
    df["覆盖可信"] = ratio.between(COVER_LO, COVER_HI)
    df["孔类别"] = np.where(df["孔号"].isin(SUSPECT_HOLES), "疑似",
                    np.where(df["孔号"].isin(CLEAN_HOLES), "干净", "未知"))

    # 各变体取值与对名义误差
    for v in VARIANTS:
        val = np.where(df[v] == "review", df["复审_m"], df["legacy_m"])
        df[v + "_取值m"] = np.round(val, 4)
        df[v + "_误差m"] = np.round(np.abs(val - df["名义m"]), 4)

    path = os.path.join(out_dir, "融合实验_分段明细.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")

    # ---- 汇总打印 ----
    print("\n========== 决策表汇总 ==========")
    print(df[["孔号", "孔段", "名义m", "legacy_m", "复审_m", "删除_m",
              "双峰", "双峰强度", "锚点_m", "实质差异", "锚点背书复审",
              "V2_融合全证据", "覆盖可信", "孔类别"]].to_string(index=False))

    trusted = df[(df["孔类别"] == "干净") & (df["覆盖可信"])]
    print(f"\n--- 干净孔覆盖可信子集（n={len(trusted)}）对名义误差 ---")
    for v in VARIANTS:
        errs = trusted[v + "_误差m"]
        print(f"{v}: 总误差 {errs.sum():.3f} m | 平均 {errs.mean():.3f} m | "
              f"最大 {errs.max():.3f} m | 判决=复审 {int((trusted[v]=='review').sum())} 段")

    susp = df[df["孔类别"] == "疑似"]
    print(f"\n--- 疑似孔（n={len(susp)}）各变体取值 ---")
    cols = ["孔段", "名义m", "legacy_m", "复审_m"] + [v + "_取值m" for v in VARIANTS]
    print(susp[cols].to_string(index=False))

    cov_q = df[(df["孔类别"] == "干净") & (~df["覆盖可信"])]
    if len(cov_q):
        print(f"\n--- 覆盖存疑段（不作真值评估，n={len(cov_q)}）---")
        print(cov_q[["孔号", "孔段", "名义m", "legacy_m", "冗余度_legacy"]].to_string(index=False))

    print(f"\n输出: {path}")


if __name__ == "__main__":
    main()
