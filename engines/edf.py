# -*- coding: utf-8 -*-
"""多参数EDF法引擎（改造自 legacy/多参数EDF法_通道修复版.py）。

保留的专属逻辑（语义不可变）：
  EDF 循环判据（n>0 且 P>0）、S0 通道修复、S1 提钻切分、S2 三类异常处理、
  S3 两点插补、S4 可选巴特沃斯滤波、端点中位数口径。
与 legacy 的对应：
  - Rotation/Pressure 缺失值按待机档(0)填充 → 引擎内部同样处理（原 print 提示
    转为 health 记录）；
  - 位移缺失保留 NaN 交 S3 两点插补（不前置插值）；
  - 电流通道选择已在预处理完成（Current 列），S0 使用其原始值；
  - --invert 等价：meta["feed_direction"]=="increase" 时位移取反；
  - 缺 Rotation/Pressure 通道时抛 EngineNotApplicable（registry 转为
    total=None 的结构化结果，替代 legacy 的 sys.exit）。
"""
import numpy as np
import pandas as pd

from .base import DrillResult, EngineNotApplicable
from .segdiff import robust_dt

METHOD_NAME = "多参数EDF修复版"
OVERRIDABLE = ("roton", "pon", "pgear", "curfloor", "minfixfeed", "upstep",
               "llim", "tmin", "lmin", "vdrift", "dwin", "plateau_lim",
               "vfast", "endk", "fc", "order",
               "no_repair_rot", "drop_fast")

DEFAULTS = dict(roton=0.0, pon=0.0, pgear=1.0, curfloor=2.0, minfixfeed=0.005,
                upstep=0.005, llim=0.6, nmax=3000.0, pmax=20.0,
                tmin=30.0, lmin=0.01, vdrift=0.01, dwin=30.0,
                plateau_lim=0.5, vfast=5.0, endk=5, fc=None, order=4,
                no_repair_rot=False, drop_fast=False)


# ------------------------- S0: 通道修复（逐字搬迁） -------------------------
def repair_rotation_dropout(rot, pre, cur, d, tsec, rot_dead=0.0, p_gear=1.0,
                            cur_floor=2.0, min_feed=0.005, gap_tol=2):
    n = len(rot)
    if cur is None:
        cur = np.full(n, cur_floor + 1.0)
    bad = (rot <= rot_dead) & (pre >= p_gear) & (cur >= cur_floor)
    runs, i = [], 0
    while i < n:
        if bad[i]:
            j, gap = i, 0
            while j + 1 < n and (bad[j + 1] or (gap := gap + 1) <= gap_tol):
                if bad[j + 1]:
                    gap = 0
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    gear_vals = rot[rot > rot_dead]
    if len(gear_vals) == 0:
        return rot, []
    gear = float(np.median(gear_vals))
    out = rot.copy()
    repaired = []
    for a, b in runs:
        feed = d[a] - d[b]
        if feed >= min_feed:
            out[a:b + 1] = gear
            repaired.append((a, b, float(feed), float(tsec[b] - tsec[a])))
    return out, repaired


# ------------------------- S1: EDF + 上升段切分（逐字搬迁） -------------------------
def edf_runs(rot, pre):
    active = (rot > 0) & (pre > 0)
    runs, i, n = [], 0, len(active)
    while i < n:
        if active[i]:
            j = i
            while j + 1 < n and active[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def split_tripping(d, runs, up_step=0.005):
    sub, frag = [], 0
    for a, b in runs:
        start = a
        for i in range(a + 1, b + 1):
            if d[i] > d[i - 1] + up_step:
                if i - 1 >= start:
                    if i - start >= 3:
                        sub.append((start, i - 1))
                    else:
                        frag += 1
                start = i
        if b >= start:
            if b - start + 1 >= 3:
                sub.append((start, b))
            else:
                frag += 1
    return sub, frag


# ------------------------- S2: 三类异常（逐字搬迁） -------------------------
def drift_mask(seg_d, ts, v_drift_m_s, win_s):
    n = len(seg_d)
    if n < max(20, int(4 * win_s)):
        return np.zeros(n, bool)
    k1, k0 = np.polyfit(ts, seg_d, 1)
    resid = seg_d - (k1 * ts + k0)
    rs = pd.Series(resid)
    w = max(3, int(win_s / max(np.median(np.diff(ts)), 1e-6)))
    dv = rs.diff(w)
    dtv = pd.Series(ts).diff(w)
    v = (dv / dtv).rolling(w, center=True, min_periods=3).mean()
    vmad = 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    thr = max(v_drift_m_s, 6.0 * vmad)
    # .copy() 必要：pandas≥2.3 Copy-on-Write 下 .values 可能返回只读视图，
    # 下方原地赋值 out[i:j+1]=False 会报 ValueError: assignment destination is read-only
    out = (v.abs() > thr).fillna(False).values.copy()
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j + 1 < n and out[j + 1]:
                j += 1
            if abs(seg_d[j] - seg_d[i]) < 0.01:
                out[i:j + 1] = False
            i = j + 1
        else:
            i += 1
    return out


def fast_mask(seg_d, ts, v_fast, win=11, exc_min=0.02):
    n = len(seg_d)
    if n < win + 5:
        return np.zeros(n, bool), 0.0
    v = (pd.Series(seg_d).diff(win - 1)
         / pd.Series(np.diff(ts, prepend=ts[0])).rolling(win - 1).sum())
    fast = (v.abs().fillna(0).values > v_fast)
    fast = (pd.Series(fast).rolling(3, center=True).max()
            .fillna(0).values > 0)
    head = fast[: 3 * win]
    if head.any():
        f0 = int(np.argmax(head))
        j, gap = f0, 0
        while j < n and (fast[j] or (gap := gap + 1) <= 3):
            if fast[j]:
                gap = 0
            j += 1
        exc = seg_d[0] - seg_d[j]
        if exc >= exc_min:
            m = np.zeros(n, bool)
            m[:j] = True
            return m, exc
    return np.zeros(n, bool), 0.0


def tail_plateau_mask(seg_d, tsec, plateau_lim=0.5):
    n = len(seg_d)
    out = np.zeros(n, bool)
    if n < 2 or seg_d[-1] >= plateau_lim:
        return out
    j = n - 1
    while j - 1 >= 0 and seg_d[j - 1] == seg_d[-1]:
        j -= 1
    if j < n - 1:
        out[j:] = True
    return out


# ------------------------- S3/S4/端点（逐字搬迁） -------------------------
def two_point_interp(seg_d, ts):
    s = pd.Series(seg_d, index=ts)
    return s.interpolate(method="index", limit_area="inside").values


def butter_filter(seg_d, fs, fc, order=4):
    from scipy.signal import butter, filtfilt
    b, a = butter(order, fc / (fs / 2.0), "low")
    pad = min(3 * (max(len(a), len(b)) - 1), len(seg_d) // 3)
    if pad < 8:
        return seg_d
    return filtfilt(b, a, seg_d, padlen=pad)


def endpoint_median(seg_d, k, head=True):
    kk = min(k, max(1, len(seg_d) // 3))
    if head:
        return float(np.median(seg_d[:kk]))
    return float(np.median(seg_d[-kk:]))


# ------------------------- 主接口 -------------------------
def compute(df: pd.DataFrame, meta: dict, **overrides) -> DrillResult:
    res = DrillResult(method=METHOD_NAME)
    # collect_diag：诊断旁路开关（v1.13），只采集展示用中间量，不改任何计算
    collect_diag = bool(overrides.pop("collect_diag", False))
    cfg = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}

    # 适用性：EDF 判据依赖转速/压力通道
    if not df["Rotation"].notna().any() or not df["Pressure"].notna().any():
        raise EngineNotApplicable("缺少 Rotation/Pressure 通道，EDF 循环判据无输入")
    # legacy load_data：转速/压力缺失按待机档(0)
    fill_notes = []
    rot_s = df["Rotation"].astype(float)
    pre_s = df["Pressure"].astype(float)
    for colname, s in (("Rotation", rot_s), ("Pressure", pre_s)):
        nmiss = int(s.isna().sum())
        if nmiss:
            fill_notes.append(f"{colname} 列 {nmiss} 个缺失值按待机档(0)处理")
    rot, pre = rot_s.fillna(0.0).values, pre_s.fillna(0.0).values
    if df["Current"].notna().any():
        cur_arr = df["Current"].astype(float).values
    else:
        cur_arr = None
        fill_notes.append("无有效电流通道，S0 修复判据不参与电流条件")

    d = df["Displacement_raw"].astype(float).values.copy()
    if meta.get("feed_direction") == "increase":
        d = -d
    t = df["t"]
    tsec = df["tsec"].values
    fs = 1.0 / robust_dt(tsec)
    n = len(df)
    res.params = dict(cfg)

    # S0 → S1
    repair_log = []
    rot_work = rot.copy()
    if not cfg["no_repair_rot"]:
        rot_work, repair_log = repair_rotation_dropout(
            rot_work, pre, cur_arr, d, tsec,
            rot_dead=max(cfg["roton"], 0.0), p_gear=cfg["pgear"],
            cur_floor=cfg["curfloor"], min_feed=cfg["minfixfeed"])

    runs = edf_runs(np.where(cfg["roton"] > 0, rot_work - cfg["roton"], rot_work),
                    np.where(cfg["pon"] > 0, pre - cfg["pon"], pre))
    subs, frag = split_tripping(d, runs, cfg["upstep"])

    cand, drop_spans = [], []
    sub_stat = {}            # 诊断旁路（v1.13）：各切分子段判决轨迹
    for a, b in subs:
        Ls_raw, Le_raw = d[a], d[b]
        foot_raw = Ls_raw - Le_raw
        if collect_diag:
            sub_stat[(a, b)] = {"进尺m": float(foot_raw), "判决": "边界剔除"}
        if not (0.0 < foot_raw <= cfg["llim"]) or \
           rot_work[a:b + 1].max() > cfg["nmax"] or pre[a:b + 1].max() > cfg["pmax"]:
            drop_spans.append((a, b))
            continue
        if collect_diag:
            sub_stat[(a, b)]["判决"] = "候选"
        cand.append((a, b))

    kept, seg_rows = [], []
    d_work = d.copy()
    for k, (a, b) in enumerate(cand):
        dur = tsec[b] - tsec[a]
        foot = d[a] - d[b]
        if dur < cfg["tmin"] or foot < cfg["lmin"]:
            if collect_diag:
                sub_stat[(a, b)]["判决"] = "过短剔除"
            drop_spans.append((a, b))
            seg_rows.append({"段号": k, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                             "时长s": round(dur, 1), "进尺m": round(foot, 4),
                             "类别": "过短钻进段(删除)"})
            continue
        dm = drift_mask(d[a:b + 1], tsec[a:b + 1],
                        cfg["vdrift"] / 1000.0 / 60.0, cfg["dwin"])
        fm, exc = fast_mask(d[a:b + 1], tsec[a:b + 1], cfg["vfast"] / 1000.0) \
                  if cfg["drop_fast"] else (np.zeros(b - a + 1, bool), 0.0)
        pm = tail_plateau_mask(d[a:b + 1], tsec[a:b + 1], cfg["plateau_lim"])
        mask = dm | fm | pm
        d_work[a:b + 1][mask] = np.nan
        kept.append((a, b))
        tag = "正常"
        if dm.any(): tag += f"+漂移段({int(dm.sum())}点→两点线性插补)"
        if fm.any(): tag += f"+快速给进(到位{exc*1000:.0f}mm→剔除)"
        if pm.any(): tag += f"+尾部平台({int(pm.sum())}点→剔除)"
        seg_rows.append({"段号": k, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                         "时长s": round(dur, 1), "进尺m": round(foot, 4), "类别": tag})

    # ---- 孔内工况分析（只读标识，v1.12）：(P,N) 反相关模式 ----
    # EDF 必带 Rotation/Pressure（缺则整引擎不适用），启用 (P,N) 反相关模式：
    # 扫孔 = 带压慢转拖曳（高压低转），真钻进硬岩 = 高压高转（正相关则不动手，
    # KZK43 各段实证）。只标识、不剔除：本块不改变 kept，结论挂 params 供
    # 对照表/孔级聚合使用。
    from .contrast import analyze_conditions
    if len(kept) >= 2:
        _v = np.array([max((d[a] - d[b]) / max(tsec[b] - tsec[a], 1e-9) * 1000.0, 1e-6)
                       for a, b in kept])
        _dur = np.array([max(tsec[b] - tsec[a], 1e-9) for a, b in kept])
        _gap = np.array([tsec[a] - tsec[kept[k - 1][1]] if k > 0 else np.inf
                         for k, (a, b) in enumerate(kept)])
        _f2 = np.minimum(_gap / _dur, 1e3)           # 前隙/段时长（首段→大值）
        _feed = np.array([max(d[a] - d[b], 0.0) for a, b in kept])
        # (P,N) 反相关模式：EDF 必带 Rotation/Pressure（缺则整引擎不适用）
        _n_rot = np.array([np.median(rot[a:b + 1]) for a, b in kept])
        _f2 = np.array([np.median(pre[a:b + 1]) for a, b in kept])
        _an = analyze_conditions(_v, _f2, _feed, n_rot=_n_rot,
                                 collect_diag=collect_diag)
        res.params["工况分析"] = _an
        if _an["verdict"] == "可疑":
            res.add_warning(_an["report"])

    # ---- 诊断旁路（v1.13）：循环段判决清单，只读不改结算 ----
    if collect_diag:
        for a, b in kept:
            sub_stat[(a, b)]["判决"] = "计入"
        res.diag = {
            "llim": cfg["llim"], "tmin": cfg["tmin"], "lmin": cfg["lmin"],
            "cycles": [{"开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                        "进尺m": round(st["进尺m"], 4), "判决": st["判决"]}
                       for (a, b), st in sorted(sub_stat.items())],
        }

    # S3
    for a, b in kept:
        s = two_point_interp(d_work[a:b + 1], tsec[a:b + 1])
        s = pd.Series(s).ffill().bfill().values
        d_work[a:b + 1] = s

    # S4
    if cfg["fc"]:
        for a, b in kept:
            d_work[a:b + 1] = butter_filter(d_work[a:b + 1], fs, cfg["fc"], cfg["order"])

    # 端点进尺与累计
    cum = np.full(n, np.nan)
    acc = 0.0
    for a, b in kept:
        Ls = endpoint_median(d_work[a:b + 1], cfg["endk"], head=True)
        Le = endpoint_median(d_work[a:b + 1], cfg["endk"], head=False)
        acc += Ls - Le
        cum[a:b + 1] = acc
    for i in range(1, n):
        if np.isnan(cum[i]):
            cum[i] = cum[i - 1] if not np.isnan(cum[i - 1]) else cum[i]

    eff = sum(endpoint_median(d_work[a:b + 1], cfg["endk"], True)
              - endpoint_median(d_work[a:b + 1], cfg["endk"], False) for a, b in kept)
    drill_s = sum(tsec[b] - tsec[a] for a, b in kept)
    total_s = tsec[-1] - tsec[0]

    # 计入掩码（有效钻进段）
    mask_inc = np.zeros(n, bool)
    for a, b in kept:
        mask_inc[a:b + 1] = True

    res.total = float(eff)
    res.segments = pd.DataFrame(seg_rows)
    res.mask_included = mask_inc
    res.cumulative = cum

    n_drift = sum(1 for r in seg_rows if "漂移段" in r["类别"])
    n_fast = sum(1 for r in seg_rows if "快速给进" in r["类别"])
    n_plat = sum(1 for r in seg_rows if "尾部平台" in r["类别"])
    res.health["metrics"] = {
        "EDF循环数": len(runs), "切分子段数": len(subs), "提钻抖动碎片": frag,
        "边界过滤剔除": len(subs) - len(cand), "过短段剔除": len(cand) - len(kept),
        "有效钻进段": len(kept),
        "纯钻进时间min": round(drill_s / 60, 1),
        "纯钻时间占比": round(100 * drill_s / max(total_s, 1e-9), 1),
        "平均纯钻速mm_s": round(eff / max(drill_s, 1e-9) * 1000, 2),
        "漂移段": n_drift, "快速给进段": n_fast, "尾部平台段": n_plat,
    }
    if repair_log:
        res.health["metrics"]["S0修复段数"] = len(repair_log)
        res.health["metrics"]["S0修复行数"] = sum(b - a + 1 for a, b, _, _ in repair_log)
        res.health["metrics"]["S0修复位移下降m"] = round(sum(f for _, _, f, _ in repair_log), 3)
    if fill_notes:
        res.health["warnings"].extend(fill_notes)
    res.notes = ("输出为累计有效给进量；复钻取心重复计深是物理盲区，非孔深本身。"
                 "过短段阈值(tmin/lmin)须按钻机工况标定")
    return res
