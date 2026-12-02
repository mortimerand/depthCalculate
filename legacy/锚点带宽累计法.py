#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
锚点带宽累计法.py
==============================
仅位移-时间数据的有效钻进给进量自动测算（无名义孔长 / 无校验数据版）

适用前提
--------
智能钻机尚不成熟、转速/压力等通道难以长期稳定服役，现场只有油缸位移+时间
记录。本脚本把标定完全自动化（零人工常数），并以"健康度指标 + 告警"替代
名义孔段长/班报等外部校验。

标定规则（全部从数据自身读出）
------------------------------
  band      ← 单步位移非零众数(量化步长) × 5
  采样周期  ← dt 中位数
  v_fast    ← band/(1.5·Δt)   【n 空间格点边界：n=1 判快】
  v_settle  ← band/(2.5·Δt)   【n=2 迟滞带，n≥3 判有效】
  cgap      ← 显著回退 onset 间隔的 q25，截断 [10, 300] s
  触发逻辑  ← 混合 m-of-n：单采样点多带宽跳变(>2×band，量化噪声物理上不可
              能产生)立即判快；单带宽快速移动需连续 2 次；v < v_settle 单次解除

预期精度（KZK43 五段验证，对照多参数 EDF 事后评估，非选择依据）
--------------------------------------------------------------
  总量偏差约 ±5~10%；孔段级可能出现 >20% 离群（待机慢速给进结构性偏差源），
  必须结合健康度告警判断，不可静默采信。

用法
----
  python 锚点带宽累计法.py 数据.csv [--seg] [--plot] [--invert]
  --invert: 若给进方向为位移增大（安装方向相反）时取反
"""

import argparse
import sys
import numpy as np
import pandas as pd


# ---------------- 数据读取（含时间格式自适应） ----------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", na_values=["N/A"])
    df.columns = df.columns.str.strip()
    if "Time" not in df.columns or "Displacement" not in df.columns:
        sys.exit("错误：数据需包含 Time 与 Displacement 列")
    s = df["Time"].astype(str)
    t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    if t.isna().any():  # MM:SS.f（可能整点回绕）→ 重建连续时间轴
        mmss = s.str.extract(r"(?P<m>\d+):(?P<s>\d+\.?\d*)")
        if mmss.isna().any(axis=None):
            sys.exit("错误：无法解析 Time 列格式")
        tsec = mmss["m"].astype(float) * 60 + mmss["s"].astype(float)
        dt = tsec.diff()
        wrap = (dt < -100).cumsum()          # 整点回绕检测：大幅负跳变
        if wrap.iloc[-1] > 0:
            print(f"[提示] 时间戳存在 {int(wrap.iloc[-1])} 次整点回绕，已重建连续时间轴")
        tsec = tsec + wrap * 3600.0
        df["t"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(tsec - tsec.iloc[0], unit="s")
    else:
        df["t"] = t
    df = df.sort_values("t").reset_index(drop=True)
    if df["Displacement"].isna().any():
        n = int(df["Displacement"].isna().sum())
        print(f"[警告] 位移缺失 {n} 点，已线性插值")
        df["Displacement"] = df["Displacement"].interpolate(method="linear")
    return df


# ---------------- 全自动标定 ----------------
def auto_params(d: np.ndarray, tsec: np.ndarray) -> dict:
    steps = np.abs(np.diff(d))
    steps = steps[steps > 1e-6]
    step = float(np.median(np.round(steps, 3)))
    band = 5.0 * step
    dt_med = float(np.median(np.diff(tsec)))
    v_fast = band / (1.5 * dt_med)
    v_settle = band / (2.5 * dt_med)
    return dict(step=step, band=band, dt_med=dt_med,
                v_fast=v_fast, v_settle=v_settle, big=2.0, k=2)


def auto_cgap(d, tsec, band, events) -> float:
    """显著回退 onset 间隔 q25（与完整管线一致：episode 累计≥0.05m 的簇首）"""
    lift_idx = [i for i, _, k in events if k == "lift"]
    lt = tsec[np.asarray(lift_idx)] if lift_idx else np.empty(0)
    sig_t = []
    if len(lt):
        amt_of = {i: amt for i, amt, k in events if k == "lift"}
        gs = 0
        for kk in range(1, len(lt) + 1):
            if kk == len(lt) or lt[kk] - lt[kk - 1] > 2.0:
                if sum(amt_of[i] for i in lift_idx[gs:kk]) >= 0.05:
                    sig_t.append(lt[gs])
                gs = kk
    intervals = np.diff(sig_t) if len(sig_t) > 1 else np.array([60.0])
    return float(np.clip(np.percentile(intervals, 25), 10, 300)), len(sig_t)


# ---------------- 锚点累计器（混合 m-of-n 触发） ----------------
def anchor_pass_hybrid(d, tsec, band, v_fast, v_settle, k=2, big=2.0):
    anchor = d[0]; last_move = tsec[0]
    feed = lift = 0.0; in_fast = False; consec = 0
    events = []; anchors = np.empty_like(d)
    for i in range(len(d)):
        x = d[i]
        if x < anchor - band:
            amt = (anchor - band) - x
            dt = tsec[i] - last_move
            v = band / dt if dt > 0 else np.inf
            if v > v_fast:
                consec += 1
                if not in_fast and (consec >= k or amt > big * band):
                    in_fast = True
            else:
                consec = 0
                if in_fast and v < v_settle:
                    in_fast = False
            feed += amt
            events.append((i, amt, "fast" if in_fast else "eff"))
            anchor = x + band; last_move = tsec[i]
        elif x > anchor + band:
            amt = x - (anchor + band)
            lift += amt
            events.append((i, amt, "lift"))
            anchor = x - band; last_move = tsec[i]
        anchors[i] = anchor
    return feed, lift, events, anchors


# ---------------- 扰动区 / 核销（与原版脚本同逻辑） ----------------
def detect_jumps(d, jump_max):
    dd = np.diff(d)
    idx = np.where(np.abs(dd) > jump_max)[0]
    return [(int(i), float(dd[i])) for i in idx]


def mark_suspicious(events, tsec, jump_idx, cgap, post, jwin, retract_min):
    lift_idx = [i for i, _, k in events if k == "lift"]
    lift_t = tsec[np.asarray(lift_idx, dtype=int)] if lift_idx else np.empty(0)
    sig_t = []
    if len(lift_t):
        amt_of = {i: amt for i, amt, k in events if k == "lift"}
        grp_start = 0
        for n in range(1, len(lift_t) + 1):
            if n == len(lift_t) or lift_t[n] - lift_t[n - 1] > 2.0:
                grp_amt = sum(amt_of[i] for i in lift_idx[grp_start:n])
                if grp_amt >= retract_min:
                    sig_t.append(lift_t[grp_start])
                grp_start = n
    zones = []
    cs = 0
    for n in range(1, len(sig_t) + 1):
        if n == len(sig_t) or sig_t[n] - sig_t[n - 1] > cgap:
            if n - cs >= 2:
                zones.append((sig_t[cs], sig_t[n - 1] + post))
            cs = n
    for j in jump_idx:
        zones.append((tsec[j], tsec[j] + jwin))
    zones.sort()
    merged = []
    for a, b in zones:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    susp = 0.0
    for n, (i, amt, kind) in enumerate(events):
        if kind != "eff":
            continue
        ti = tsec[i]
        if any(a <= ti <= b for a, b in merged):
            events[n] = (i, amt, "susp")
            susp += amt
    return susp, merged


def hysteresis_segments(d, anchors):
    seg_min = anchors[0]; start = 0; segs = []
    for i in range(1, len(anchors)):
        if anchors[i] > anchors[i - 1]:
            segs.append((start, i - 1)); start = i; seg_min = anchors[i]
        elif anchors[i] < seg_min:
            seg_min = anchors[i]
    segs.append((start, len(anchors) - 1))
    return segs


def mark_credit_back(events, anchors, segs, tsec, zones, min_seg=0.2):
    credit = 0.0
    for a, b in segs:
        if anchors[a] - anchors[a:b + 1].min() < min_seg:
            continue
        for za, zb in zones:
            if tsec[b] <= zb or tsec[a] > zb:
                continue
            for n, (i, amt, kind) in enumerate(events):
                if kind == "susp" and a <= i <= b and za <= tsec[i] <= zb:
                    events[n] = (i, amt, "credit")
                    credit += amt
    return credit


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--seg", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--invert", action="store_true", help="给进方向为位移增大时取反")
    args = ap.parse_args()

    df = load_data(args.csv)
    d = df["Displacement"].values.astype(float)
    if args.invert:
        d = -d
    t = df["t"]
    tsec = (t - t.iloc[0]).dt.total_seconds().values  # 单位无关，兼容datetime64[us/ms]

    P = auto_params(d, tsec)
    feed, lift, events, anchors = anchor_pass_hybrid(
        d, tsec, P["band"], P["v_fast"], P["v_settle"], P["k"], P["big"])
    cgap, n_sig = auto_cgap(d, tsec, P["band"], events)
    jumps = detect_jumps(d, 0.05)
    susp, zones = mark_suspicious(events, tsec, [i for i, _ in jumps],
                                  cgap, 60.0, 30.0, 0.05)
    segs = hysteresis_segments(d, anchors)
    credit = mark_credit_back(events, anchors, segs, tsec, zones)

    fast = sum(a for _, a, k in events if k == "fast")
    eff = sum(a for _, a, k in events if k in ("eff", "credit"))
    cut_share = 1 - eff / feed if feed > 0 else 0.0
    n_down = sum(1 for _, _, k in events if k in ("eff", "fast"))
    dt_irr = (np.percentile(np.diff(tsec), 95) - P["dt_med"]) / P["dt_med"]

    print("=" * 64)
    print(f"数据文件      : {args.csv}")
    print(f"记录时长      : {(t.iloc[-1]-t.iloc[0]).total_seconds()/3600:.2f} h | 点数 {len(df)}")
    print("-" * 64)
    print("【自动标定参数】")
    print(f"  量化步长    : {P['step']*1000:.1f} mm  →  band = {P['band']*1000:.1f} mm")
    print(f"  采样周期    : {P['dt_med']*1000:.0f} ms ({1/P['dt_med']:.1f} Hz)")
    print(f"  v_fast      : {P['v_fast']*1000:.1f} mm/s (n=1 格点边界)")
    print(f"  v_settle    : {P['v_settle']*1000:.1f} mm/s (n=2 迟滞带)")
    print(f"  触发规则    : 多带宽跳变(>{P['big']:.1f}×band)立即判快; 单带宽快速连续 {P['k']} 次")
    print(f"  cgap        : {cgap:.0f} s (显著回退 {n_sig} 次)")
    print("-" * 64)
    print("【结果】")
    print(f"  [口径1] 累计给进量          : {feed:.3f} m   ← 上限参考, ≠孔深")
    print(f"  [口径2] 有效钻进给进量      : {eff:.3f} m   ← 主输出")
    print(f"  (参考)  回退量              : {lift:.3f} m")
    print(f"  剔除快速到位(含减速尾)      : {fast:.3f} m")
    print(f"  可疑给进(高扰动区, 另列核销): {susp-credit:.3f} m")
    print(f"  段首误伤核销加回            : {credit:.3f} m")
    print("-" * 64)
    print("【健康度指标与告警】(无外部校验时的质量控制)")
    warns = []
    print(f"  剔除占比(1-口径2/口径1)     : {100*cut_share:.1f}%")
    if cut_share > 0.50:
        warns.append("剔除占比>50%: 大量给进被判为快速/扰动, 结果可能偏低, 建议人工复核")
    if cut_share < 0.05:
        warns.append("剔除占比<5%: 疑快速工况未被识别, 检查给进方向(必要时 --invert)")
    if n_down > 0:
        # 单带宽快速(n=1)移动占比: 用 anchor 移动间隔≤1.5·dt_med 近似
        n1 = 0; prev = None
        for i, _, k in events:
            if k in ("eff", "fast"):
                if prev is not None and (tsec[i]-prev) <= 1.5*P["dt_med"]:
                    n1 += 1
                prev = tsec[i]
        print(f"  n=1 快速移动占比            : {100*n1/n_down:.1f}%")
        if n1/n_down < 0.05:
            warns.append("n=1 快速移动占比极低: 疑采样率异常或给进方向相反")
    if dt_irr > 0.5:
        warns.append(f"采样间隔不规则(P95/median-1={dt_irr:.2f}): 速度判据可靠性下降")
    if n_sig < 10:
        warns.append(f"显著回退样本不足({n_sig}次): cgap 标定可信度低")
    if warns:
        for w in warns:
            print(f"  [告警] {w}")
    else:
        print("  全部健康度指标在常规范围内")
    print("-" * 64)
    print("注1: 复钻取心重复计深为物理盲区, 有效给进量≠孔深, 需班报/丈量核销。")
    print("注2: 无名义孔长/多参数/班报校验时, 本结果预期总量偏差约±5~10%,")
    print("     孔段级可能>20%, 请以健康度告警为准决定是否采信。")

    if args.seg:
        rows = []
        for kk, (a, b) in enumerate(segs):
            rows.append({"段号": kk, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                         "段进尺m": round(float(anchors[a]-anchors[a:b+1].min()), 4),
                         "时长s": int((t.iloc[b]-t.iloc[a]).total_seconds())})
        out = args.csv.rsplit("/", 1)[-1].replace(".csv", "_自动行程统计.csv")
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"逐段清单已保存: {out}")
    if args.plot:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        cls = np.array(["none"]*len(d), dtype=object)
        last = "none"
        acc = np.zeros(len(d)); a2 = 0.0
        for i, amt, kind in events:
            c = "eff" if kind in ("eff", "credit") else kind
            if c in ("eff",):
                a2 += amt
            acc[i] = a2; cls[i] = c
        for i in range(len(cls)):
            if cls[i] == "none":
                cls[i] = last
            else:
                last = cls[i]
        for i in range(1, len(acc)):
            if acc[i] == 0: acc[i] = acc[i-1]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(28, 9), dpi=150, sharex=True)
        ax1.plot(t, d, lw=0.3, color="0.75")
        idx = np.where(cls == "eff")[0]
        first = True
        for grp in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(grp) == 0: continue
            ax1.plot(t.iloc[grp], d[grp], lw=1.2, color="tab:green",
                     label="计入有效给进" if first else None)
            first = False
        ax1.set_ylabel("位移 (m)"); ax1.legend(loc="upper right")
        ax1.set_title("位移-时间：计入有效给进的部分（绿色）"); ax1.grid(alpha=0.3)
        ax2.plot(t, acc, lw=1.0, color="tab:green")
        ax2.set_ylabel("累计有效给进 (m)"); ax2.set_xlabel("时间")
        ax2.set_title(f"累计有效给进-时间（终值 {acc[-1]:.3f} m）"); ax2.grid(alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        fig.autofmt_xdate(); fig.tight_layout()
        out_png = args.csv.rsplit("/", 1)[-1].replace(".csv", "_自动有效给进图.png")
        fig.savefig(out_png); plt.close(fig)
        print(f"计入图已保存: {out_png}")


if __name__ == "__main__":
    main()
