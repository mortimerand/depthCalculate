# -*- coding: utf-8 -*-
"""锚点带宽累计法引擎（改造自 legacy/锚点带宽累计法.py）。

保留的专属逻辑（语义不可变）：
  n 空间格点触发（混合 m-of-n）、回退检测、扰动区核销与误伤加回。
与 legacy 的对应：load_data 插值/invert 同 segdiff；判据逻辑逐字搬迁。
"""
import numpy as np
import pandas as pd

from .base import DrillResult
from .segdiff import robust_dt

METHOD_NAME = "锚点带宽法"
OVERRIDABLE = ()   # 现状全部自动标定；预留接口


def auto_params(d, tsec):
    steps = np.abs(np.diff(d))
    steps = steps[steps > 1e-6]
    step = float(np.median(np.round(steps, 3)))
    band = 5.0 * step
    dt_med = robust_dt(tsec)
    v_fast = band / (1.5 * dt_med)
    v_settle = band / (2.5 * dt_med)
    return dict(step=step, band=band, dt_med=dt_med,
                v_fast=v_fast, v_settle=v_settle, big=2.0, k=2)


def auto_cgap(d, tsec, band, events):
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


def compute(df: pd.DataFrame, meta: dict, **overrides) -> DrillResult:
    res = DrillResult(method=METHOD_NAME)
    # collect_diag：诊断旁路开关（v1.13），只采集展示用中间量，不改任何计算
    collect_diag = bool(overrides.pop("collect_diag", False))

    d = df["Displacement_raw"].astype(float).copy()
    if d.isna().any():
        d = d.interpolate(method="linear")
    d = d.values
    if meta.get("feed_direction") == "increase":
        d = -d
    t = df["t"]
    tsec = df["tsec"].values

    P = auto_params(d, tsec)
    feed, lift, events, anchors = anchor_pass_hybrid(
        d, tsec, P["band"], P["v_fast"], P["v_settle"], P["k"], P["big"])
    cgap, n_sig = auto_cgap(d, tsec, P["band"], events)
    jumps = detect_jumps(d, 0.05)
    susp, zones = mark_suspicious(events, tsec, [i for i, _ in jumps],
                                  cgap, 60.0, 30.0, 0.05)
    segs = hysteresis_segments(d, anchors)
    credit = mark_credit_back(events, anchors, segs, tsec, zones)

    # ---- 孔内工况分析（只读标识，v1.12）：(P,N) 反相关优先，无通道退化为节奏特征 ----
    # 只标识、不剔除：本块不改变 events/anchors，结论挂 params 供对照表/孔级聚合。
    from .contrast import analyze_conditions
    if len(segs) >= 2:
        _v, _f2, _feed = [], [], []
        for k, (a, b) in enumerate(segs):
            dur = max(tsec[b] - tsec[a], 1e-9)
            foot = max(anchors[a] - anchors[a:b + 1].min(), 0.0)
            # 退化微段（时长过短/进尺低于量化步）不参与聚类，避免虚假巨速
            _ok = dur >= 5 * P["dt_med"] and foot >= 5 * P["step"]
            _v.append(foot / dur * 1000.0 if _ok else np.nan)
            nxt = tsec[segs[k + 1][0]] if k + 1 < len(segs) else tsec[-1]
            _f2.append(max(nxt - tsec[b], 0.0) / dur)      # 次间隙停顿/段时长
            _feed.append(foot)
        # 有 Pressure/Rotation 通道时启用 (P,N) 反相关模式（扫孔=带压慢转拖曳）
        _n_rot = None
        if df["Pressure"].notna().any() and df["Rotation"].notna().any():
            _Pv = df["Pressure"].values
            _Nv = df["Rotation"].values
            _n_rot = np.array([np.median(_Nv[a:b + 1]) for a, b in segs])
            _f2 = [np.median(_Pv[a:b + 1]) for a, b in segs]              # 压力中位
        _an = analyze_conditions(np.array(_v), np.array(_f2),
                                 np.array(_feed), n_rot=_n_rot,
                                 collect_diag=collect_diag)
        res.params["工况分析"] = _an
        if _an["verdict"] == "可疑":
            res.add_warning(_an["report"])

    # ---- 诊断旁路（v1.13）：锚点轨迹/事件清单/核销区，只读不改结算 ----
    if collect_diag:
        res.diag = {
            "anchors": anchors.copy(),
            "band": P["band"], "step": P["step"], "dt_med": P["dt_med"],
            "v_fast_mm_s": P["v_fast"] * 1000.0,
            "v_settle_mm_s": P["v_settle"] * 1000.0,
            "events": {"i": [i for i, _a, _k in events],
                       "amt": [a for _i, a, _k in events],
                       "kind": [k for _i, _a, k in events]},
            "zones": [(float(za), float(zb)) for za, zb in zones],
            "cgap": cgap,
        }

    fast = sum(a for _, a, k in events if k == "fast")
    eff = sum(a for _, a, k in events if k in ("eff", "credit"))
    cut_share = 1 - eff / feed if feed > 0 else 0.0
    n_down = sum(1 for _, _, k in events if k in ("eff", "fast"))
    dt_irr = ((np.percentile(np.diff(tsec), 95) - P["dt_med"]) / P["dt_med"]
              if P["dt_med"] > 0 else 0.0)

    # 计入掩码与累计曲线（legacy --plot 分类口径逐条复刻）
    cls = np.array(["none"] * len(d), dtype=object)
    acc = np.zeros(len(d)); a2 = 0.0
    for i, amt, kind in events:
        c = "eff" if kind in ("eff", "credit") else kind
        if c in ("eff",):
            a2 += amt
        acc[i] = a2; cls[i] = c
    last = "none"
    for i in range(len(cls)):
        if cls[i] == "none":
            cls[i] = last
        else:
            last = cls[i]
    for i in range(1, len(acc)):
        if acc[i] == 0:
            acc[i] = acc[i - 1]

    rows = [{"段号": kk, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
             "段进尺m": round(float(anchors[a] - anchors[a:b + 1].min()), 4),
             "时长s": int((t.iloc[b] - t.iloc[a]).total_seconds())}
            for kk, (a, b) in enumerate(segs)]

    res.total = float(eff)
    res.segments = pd.DataFrame(rows)
    res.mask_included = (cls == "eff")
    res.cumulative = acc
    # v1.13 修复：v1.12 此处为整体赋值，会把上文工况分析块写入 params 的
    # 「工况分析」结论覆盖丢弃，导致锚点法从未参与分段交叉印证；改为 update。
    res.params.update({**P, "cgap": cgap, "n_sig": n_sig})

    warns = []
    if cut_share > 0.50:
        warns.append("剔除占比>50%: 大量给进被判为快速/扰动, 结果可能偏低, 建议人工复核")
    if cut_share < 0.05:
        warns.append("剔除占比<5%: 疑快速工况未被识别, 检查给进方向")
    n1 = 0; prev = None
    if n_down > 0:
        for i, _, k in events:
            if k in ("eff", "fast"):
                if prev is not None and (tsec[i] - prev) <= 1.5 * P["dt_med"]:
                    n1 += 1
                prev = tsec[i]
        if n1 / n_down < 0.05:
            warns.append("n=1 快速移动占比极低: 疑采样率异常或给进方向相反")
    if dt_irr > 0.5:
        warns.append(f"采样间隔不规则(P95/median-1={dt_irr:.2f}): 速度判据可靠性下降")
    if n_sig < 10:
        warns.append(f"显著回退样本不足({n_sig}次): cgap 标定可信度低")

    res.health["metrics"] = {
        "口径1_累计给进量m": round(float(feed), 3),
        "口径2_有效钻进给进量m": round(float(eff), 3),
        "(参考)回退量m": round(float(lift), 3),
        "剔除快速到位m": round(float(fast), 3),
        "可疑给进_核销后m": round(float(susp - credit), 3),
        "段首误伤加回m": round(float(credit), 3),
        "剔除占比": round(100 * cut_share, 1),
        "n1快速移动占比": round(100 * n1 / n_down, 1) if n_down else None,
        # 回退事件密度（位移可算的扫孔代理信号，v1.12.1）：次/有效米
        "回退事件密度(次/m)": round(sum(1 for _, _, k in events if k == "lift")
                                 / max(float(eff), 1e-6), 1),
    }
    res.health["warnings"] = warns
    res.notes = ("无外部校验时预期总量偏差约±5~10%，孔段级可能>20%，以健康度告警为准；"
                 "复钻取心重复计深须班报核销")
    return res
