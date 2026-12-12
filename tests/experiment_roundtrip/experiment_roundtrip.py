#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""回次时间差方案 证伪实验（离线，不进任何结算/回归路径）。

假设：干净孔每钻 ≤岩心管长度 L 必有一次长停顿（提钻+取芯+下钻），
故「两次 >T 停顿之间的累计进尺 > L」在干净孔为不可能事件；
扫孔不提钻、进尺连续累加，必然撞线。

判据（证伪）：干净孔（KZK89/KZK43/KZK48）在全部 T 档下准回次进尺
必须全 < L，方案才有存在资格；JJDQXZK02（已知扫孔）应显著超限。

数据源：位差法引擎 collect_diag 导出的【复审前】大段集（检查"数据声称的
进尺"而非"算法认可的进尺"——被复审剔除的快落段仍计入，并在证据列标注，
供人工区分「扫孔虚增」与「快落污染」两种超限归因）。

配置项（文件头 CONFIG）：岩心管长度 L、停顿阈值 T 档列表。
输出（--out 目录）：
  停顿分布_按孔.png        各孔段间停顿时长分布（对数轴 + T 档竖线）
  准回次进尺_vs_T.png      各孔准回次进尺最大值/超限数随 T 变化
  准回次进尺明细.csv       每行一个准回次：孔/段/起止/进尺/构成/超限归因证据
  超限判断依据.csv         仅超限准回次 + 人工判断依据列

用法: python tests/experiment_roundtrip/experiment_roundtrip.py <数据根目录> [--out 目录]
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from preprocess import run as preprocess_run, read_intermediate  # noqa: E402
from engines import segdiff  # noqa: E402

# ---------------- CONFIG（可配置项） ----------------
BARREL_M = 3.0                      # 岩心管长度（m）：单回次进尺物理上限
T_LIST_MIN = [10, 15, 20, 30, 45]   # 回次边界停顿阈值候选档（min）
CLEAN_HOLES = ["KZK89", "KZK43", "KZK48"]   # 干净孔（证伪判据适用）
SUSPECT_HOLES = ["JJDQXZK02"]               # 已知扫孔孔（阳性验证）


def collect_files(data_root):
    for hole in sorted(os.listdir(data_root)):
        hdir = os.path.join(data_root, hole)
        if not os.path.isdir(hdir):
            continue
        for f in sorted(os.listdir(hdir)):
            if f.lower().endswith("_data.csv"):
                yield hole, os.path.join(hdir, f), f


def strokes_of(csv_path, tmp_dir):
    """预处理 + 位差法（collect_diag），返回复审前大段集 DataFrame。"""
    pq = preprocess_run(csv_path,
                        out_path=os.path.join(tmp_dir, "exp.parquet"),
                        direction_mode="auto", direction_locked="decrease")
    df, meta = read_intermediate(pq)
    res = segdiff.compute(df, meta, collect_diag=True)
    os.remove(pq)
    st = pd.DataFrame(res.diag["strokes"])
    return st, meta


def group_rounds(st, t_s):
    """按停顿阈值 t_s 切分准回次，返回明细行列表。"""
    rounds = []
    if len(st) == 0:
        return rounds
    gid = 0
    prev_t1 = None
    for _, r in st.iterrows():
        if prev_t1 is not None and (r["t0_s"] - prev_t1) > t_s:
            gid += 1
        rounds.append({"gid": gid, **r.to_dict()})
        prev_t1 = r["t1_s"]
    return rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(os.path.abspath(args.data_root),
                                       "回次实验输出")
    tmp_dir = os.path.join(out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # ---------- 1) 采集全部大段 ----------
    all_strokes = []
    for hole, path, f in collect_files(args.data_root):
        print(f"处理 {hole}/{f} ...", flush=True)
        st, meta = strokes_of(path, tmp_dir)
        seg = (f"{meta['segment_a']:g}-{meta['segment_b']:g}"
               if meta.get("segment_a") is not None else f)
        st["孔号"] = hole
        st["孔段"] = seg
        all_strokes.append(st)
    S = pd.concat(all_strokes, ignore_index=True)
    S["下一停顿s"] = S.groupby(["孔号", "孔段"])["t0_s"].shift(-1) - S["t1_s"]

    # ---------- 2) 停顿分布（分档统计，绘图用） ----------
    gaps = S["下一停顿s"].dropna().values
    gaps = gaps[gaps > 0]

    # ---------- 3) 逐 T 档切准回次 ----------
    rows = []
    for t_min in T_LIST_MIN:
        t_s = t_min * 60.0
        for (hole, seg), sub in S.groupby(["孔号", "孔段"], sort=False):
            recs = group_rounds(sub.reset_index(drop=True), t_s)
            gdf = pd.DataFrame(recs)
            for gid, g in gdf.groupby("gid"):
                net_all = float(g["净进尺m"].clip(lower=0).sum())
                drop_m = float(g.loc[g["判决"] == "剔除", "净进尺m"]
                               .clip(lower=0).sum())
                keep_m = float(g.loc[g["判决"] == "计入", "净进尺m"]
                               .clip(lower=0).sum())
                rows.append({
                    "T_min": t_min, "孔号": hole, "孔段": seg, "准回次": int(gid),
                    "开始": g["开始"].iloc[0], "结束": g["结束"].iloc[-1],
                    "跨时长min": round((g["t1_s"].iloc[-1] - g["t0_s"].iloc[0]) / 60, 1),
                    "大段数": len(g),
                    "进尺m(全量)": round(net_all, 3),
                    "其中复审剔除段m": round(drop_m, 3),
                    "其中计入段m": round(keep_m, 3),
                    "超限m": round(max(net_all - BARREL_M, 0.0), 3),
                    "超限": bool(net_all > BARREL_M),
                })
    R = pd.DataFrame(rows)

    # ---------- 4) 判断依据列（超限归因） ----------
    def attribution(row):
        if not row["超限"]:
            return ""
        if row["其中复审剔除段m"] >= 0.5 * row["进尺m(全量)"]:
            return (f"超限主要由高速段贡献（剔除段 {row['其中复审剔除段m']} m "
                    f"占 {row['其中复审剔除段m']/row['进尺m(全量)']:.0%}）→ "
                    f"疑快落/滑移污染，非典型扫孔形态；若复审版口径下本组 "
                    f"{row['其中计入段m']} m ≤ {BARREL_M} m 则虚增由复审兜底")
        return (f"超限由常速计入段构成（计入 {row['其中计入段m']} m > "
                f"{BARREL_M} m）→ 复审无法解释，疑扫孔/重复计深或慢速虚增，"
                f"建议核查该时间窗（{row['开始']} ~ {row['结束']}）")
    R["判断依据"] = R.apply(attribution, axis=1)

    os.makedirs(out_dir, exist_ok=True)
    R.to_csv(os.path.join(out_dir, "准回次进尺明细.csv"),
             index=False, encoding="utf-8-sig")
    over = R[R["超限"]].copy()
    over.to_csv(os.path.join(out_dir, "超限判断依据.csv"),
                index=False, encoding="utf-8-sig")

    # ---------- 5) 图 ----------
    from outputs.plot import _setup_chinese_font
    plt = _setup_chinese_font()

    fig, ax = plt.subplots(figsize=(13, 7), dpi=130)
    edges = np.logspace(np.log10(3), np.log10(24 * 3600), 60)
    for hole, color in zip(sorted(S["孔号"].unique()),
                           ["tab:green", "tab:blue", "tab:orange", "tab:red"]):
        g = S.loc[S["孔号"] == hole, "下一停顿s"].dropna().values
        g = g[g > 0]
        if len(g):
            cnt, _ = np.histogram(g, bins=edges)
            ax.stairs(cnt, edges, label=f"{hole} (n={len(g)})",
                      color=color, lw=1.5)
    for t_min in T_LIST_MIN:
        ax.axvline(t_min * 60, color="0.4", ls=":", lw=1)
        ax.text(t_min * 60, ax.get_ylim()[1], f" T={t_min}min",
                rotation=90, va="top", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("相邻大段间停顿时长 (s，对数轴)")
    ax.set_ylabel("频数")
    ax.set_title("各孔段间停顿分布：换杆(min级)与提钻(≥10min级)能否分开")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "停顿分布_按孔.png"))
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=130)
    for hole, color in zip(sorted(R["孔号"].unique()),
                           ["tab:green", "tab:blue", "tab:orange", "tab:red"]):
        sub = R[R["孔号"] == hole]
        g = sub.groupby("T_min")["进尺m(全量)"].max()
        ax1.plot(g.index, g.values, "o-", color=color, label=hole)
        n_over = sub[sub["超限"]].groupby("T_min").size()
        ax2.plot(n_over.index, n_over.values, "o-", color=color, label=hole)
    ax1.axhline(BARREL_M, color="tab:red", ls="--", lw=1.5,
                label=f"岩心管 {BARREL_M} m")
    ax1.set_xlabel("T (min)")
    ax1.set_ylabel("单准回次最大进尺 (m)")
    ax1.set_title("最大准回次进尺 vs T（干净孔须全在红线以下）")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("T (min)")
    ax2.set_ylabel("超限准回次数")
    ax2.set_title("超限次数 vs T")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "准回次进尺_vs_T.png"))
    plt.close(fig)

    # ---------- 6) 摘要 ----------
    print("\n========== 证伪判据汇总 ==========")
    for hole in CLEAN_HOLES:
        sub = R[(R["孔号"] == hole) & R["超限"]]
        if len(sub) == 0:
            print(f"[通过] {hole}: 全部 T 档无超限")
        else:
            by_t = sub.groupby("T_min").size().to_dict()
            print(f"[超限] {hole}: {by_t}")
    for hole in SUSPECT_HOLES:
        sub = R[(R["孔号"] == hole) & R["超限"]]
        by_t = sub.groupby("T_min").size().to_dict()
        mx = R[R["孔号"] == hole].groupby("T_min")["进尺m(全量)"].max().to_dict()
        print(f"[阳性] {hole}: 超限数 {by_t} | 最大进尺 {mx}")
    print(f"\n输出目录: {out_dir}")


if __name__ == "__main__":
    main()
