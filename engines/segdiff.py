# -*- coding: utf-8 -*-
"""分段位差法引擎（改造自 legacy/分段位差法.py）。

保留的专属逻辑（语义不可变）：
  滑窗回归速度判据、平缓段 ε 合并、大段净值累加口径、全自动参数标定。
与 legacy 的对应：
  - load_data 的位移线性插值 → 引擎内部对 mask_missing 做同样插值；
  - --invert → meta["feed_direction"]=="increase" 时取反；
  - auto_params / window_slope / state_runs / merge_strokes 逐字搬迁；
  - print 的健康度告警 → health["warnings"]；plt 的累计曲线 → cumulative。
"""
import numpy as np
import pandas as pd

from .base import DrillResult

METHOD_NAME = "分段位差法"
# 可覆写参数（GUI 第三层调参入口），None = 沿用自动标定
# seg_v_max: 合并大段后的段平均速度复审门限（mm/s）。
#   "auto"/None = 自动标定并启用（默认）；数值 = 指定门限；False/"off" = 关闭（legacy 口径）
OVERRIDABLE = ("win", "slow_lo", "slow_hi", "min_dur", "eps", "seg_v_max")


def robust_dt(tsec) -> float:
    """采样周期中位数；大量重复时间戳(Δt=0)时退用最小正值中位数，
    避免 σ_slope=∞ 导致 win 扫描爆炸到 201（毫秒截断数据的防护）。"""
    dt = np.median(np.diff(tsec))
    if dt > 0:
        return float(dt)
    pos = np.diff(tsec)
    pos = pos[pos > 0]
    return float(np.median(pos)) if len(pos) else 0.0


# ---------------- 滑窗回归速度（逐字搬迁） ----------------
def window_slope(d, tsec, win):
    half = win // 2
    dt_med = robust_dt(tsec)
    w = (np.arange(win) - half).astype(float)
    denom = dt_med * (w ** 2).sum()
    slope = np.full(len(d), np.nan)
    slope[half:len(d) - half] = np.convolve(d, w[::-1], "valid") / denom
    for b in np.where(np.diff(tsec) > 0.35)[0]:
        lo = max(half, b - win + 1); hi = min(len(d) - half, b + 1)
        if lo < hi:
            slope[lo:hi] = np.nan
    return slope, dt_med


def state_runs(state, tsec, min_dur):
    ds = np.diff(state.astype(int))
    starts = np.where(ds == 1)[0] + 1
    ends = np.where(ds == -1)[0] + 1
    if state[0]:
        starts = np.concatenate([[0], starts])
    if state[-1]:
        ends = np.concatenate([ends, [len(state)]])
    return [(s, e - 1) for s, e in zip(starts, ends)
            if tsec[e - 1] - tsec[s] >= min_dur]


# ---------------- 全自动参数标定（逐字搬迁） ----------------
def auto_params(d, tsec):
    steps = np.abs(np.diff(d)); steps = steps[steps > 1e-6]
    step = float(np.median(np.round(steps, 3)))
    sig_q = step / np.sqrt(12.0)
    dt = robust_dt(tsec)
    sig_slope = lambda win: sig_q * np.sqrt(12.0 / win ** 3) / dt * 1000  # mm/s

    win = 11
    while 3 * sig_slope(win) > 1.0 and win < 201:
        win += 2
    slow_lo = 0.00005
    min_dur = win * dt

    slope, _ = window_slope(d, tsec, win)
    sig_s = sig_slope(win)
    moving = np.abs(slope[(~np.isnan(slope)) & (np.abs(slope) * 1000 > 5 * sig_s)]) * 1000
    slow_hi = 20.0
    moving_hist = None          # 诊断旁路（v1.13）：slow_hi 标定直方图中间量
    if len(moving) > 500:
        hist, edges = np.histogram(moving, bins=np.logspace(np.log10(0.5), np.log10(300), 40))
        hc = np.convolve(hist, np.ones(3) / 3, 'same')
        peaks = [i for i in range(2, 38)
                 if hc[i] > hc[i - 1] and hc[i] > hc[i + 1] and hc[i] > hc.max() * 0.15]
        valley_idx = None
        if len(peaks) >= 2:
            v = peaks[0] + int(np.argmin(hc[peaks[0]:peaks[1]]))
            valley_idx = v
            slow_hi = float(np.sqrt(edges[v] * edges[v + 1]))
        moving_hist = {"counts": hc, "edges": edges, "peaks": peaks,
                       "valley_idx": valley_idx, "n_moving": int(len(moving))}

    state = (slope < -slow_lo) & (slope > -slow_hi / 1000)
    state[np.isnan(slope)] = False
    runs = state_runs(state, tsec, min_dur)
    ups = [d[b:b2 + 1].max() - min(d[b], d[a2]) for (a, b), (a2, b2) in zip(runs[:-1], runs[1:])]
    eps = float(np.clip(np.percentile(ups, 25), 0.02, 0.15)) if len(ups) >= 5 else 0.10
    return dict(step=step, win=win, sig_slope=sig_s, slow_lo=slow_lo,
                slow_hi=slow_hi / 1000, min_dur=min_dur, eps=eps, n_runs=len(runs),
                moving_hist=moving_hist)


def merge_strokes(d, runs, eps):
    strokes = []
    for (a2, b2) in runs:
        if strokes:
            a, b = strokes[-1]
            if d[b:b2 + 1].max() - min(d[b], d[a2]) <= eps:
                strokes[-1] = (a, b2)
                continue
        strokes.append((a2, b2))
    return strokes


def _auto_seg_v_max_mm_s(d, tsec, strokes, n_min: int = 8):
    """段平均速度复审门限自动标定（基于合并后大段的 v 分布）。

    正常钻进大段构成低速主簇，空落/滑移/复钻段构成高速簇；对整段平均速度
    做对数直方图，双峰时取两峰之间的谷值，无清晰双峰时退化为 5 mm/s
    工艺先验，最终截断到 [3, 20] mm/s。

    返回 (门限mm/s, info)：info 为诊断旁路中间量（v1.13），含逐段速度
    序列、双峰/谷值/Tukey 细节，仅供解剖图展示，不影响门限计算本身。
    """
    info = {"thr_valley": None, "thr_box": None, "bimodal": False,
            "hist": None, "v_mm_s": []}
    vs = []
    for a, b in strokes:
        dt = float(tsec[b] - tsec[a])
        if dt > 0:
            v_mm_s = (float(d[a]) - float(d[b])) / dt * 1000.0
            if v_mm_s > 0 and np.isfinite(v_mm_s):
                vs.append(v_mm_s)
    info["v_mm_s"] = [float(x) for x in vs]
    if len(vs) < n_min:
        return 5.0, info
    v = np.asarray(vs)
    # 途径一：对数直方图双峰谷
    hist, edges = np.histogram(v, bins=np.logspace(np.log10(0.5), np.log10(300), 40))
    hc = np.convolve(hist, np.ones(3) / 3, "same")
    peaks = [i for i in range(2, 38)
             if hc[i] > hc[i - 1] and hc[i] > hc[i + 1] and hc[i] > hc.max() * 0.15]
    if len(peaks) >= 2:
        i = peaks[0] + int(np.argmin(hc[peaks[0]:peaks[1]]))
        thr_valley = float(np.sqrt(edges[i] * edges[i + 1]))
        info["bimodal"] = True
    else:
        i = None
        thr_valley = 5.0
    info["thr_valley"] = thr_valley
    info["hist"] = {"counts": hc, "edges": edges, "peaks": peaks, "valley_idx": i}
    # 途径二：箱线图 Tukey fence（Q3 + 1.5·IQR），快落占比高时约束过激谷值
    q3, q1 = np.percentile(v, 75), np.percentile(v, 25)
    thr_box = float(q3 + 1.5 * (q3 - q1))
    info["thr_box"] = thr_box
    thr = min(thr_valley, thr_box)
    return float(np.clip(thr, 3.0, 20.0)), info


def _resolve_seg_v_max(overrides, d, tsec, strokes):
    """返回 (门限mm/s 或 None, 模式str, 标定info)。None=关闭。"""
    svm = overrides.get("seg_v_max", "auto")
    if svm is False or (isinstance(svm, str) and svm.lower() == "off"):
        return None, "off", {}
    if svm is None or svm == "auto":
        thr, info = _auto_seg_v_max_mm_s(d, tsec, strokes)
        return thr, "auto", info
    v = float(svm)
    if not np.isfinite(v) or v <= 0:
        return None, "off", {}
    return v, "manual", {}


def _fused_review(overrides, d, tsec, strokes):
    """融合决策表（v1.14）：复审删除 当且仅当 实质差异 ∧ 双峰 ∧ 锚点背书复审。

    三条件（实验依据 tests/experiment_fusion，25 段决策面干净分离）：
      1. 实质差异：删除量 > max(fused_mat_pct% × legacy, fused_mat_abs)
         —— 差异不实质时不做基于速度分布的删除；
      2. 双峰：段平均速度对数直方图呈双峰（删除的速度学证据成立）；
      3. 锚点背书：|锚点 − 复审版| < |锚点 − legacy|（独立引擎认同删除方向）。
    无锚点参照（standalone 调用未注入 fused_anchor_ref_m）时退化为 auto
    语义（按双峰谷门限复审），证据照常记录。

    返回 (门限mm/s 或 None, "fused", info, fused_info)；verdict=legacy 时门限
    为 None（保留全集，等价该段按 legacy 口径结算）。
    """
    thr, info = _auto_seg_v_max_mm_s(d, tsec, strokes)
    anchor_ref = overrides.get("fused_anchor_ref_m")
    mat_pct = float(overrides.get("fused_mat_pct", 3.0))
    mat_abs = float(overrides.get("fused_mat_abs", 0.05))
    legacy_m = review_m = 0.0
    for a, b in strokes:
        dt = float(tsec[b] - tsec[a])
        net = float(d[a]) - float(d[b])
        v = net / dt * 1000.0 if dt > 0 else np.inf
        legacy_m += net
        if v <= thr:
            review_m += net
    drop_m = legacy_m - review_m
    mat = max(mat_pct / 100.0 * legacy_m, mat_abs)
    material = drop_m > mat
    bimodal = bool(info.get("bimodal"))
    endorse = (None if anchor_ref is None
               else abs(float(anchor_ref) - review_m) < abs(float(anchor_ref) - legacy_m))
    fused_info = {"legacy_m": round(legacy_m, 4), "复审_m": round(review_m, 4),
                  "评估门限mm_s": round(thr, 4),
                  "删除_m": round(drop_m, 4), "实质阈值_m": round(mat, 4),
                  "实质差异": bool(material), "双峰": bimodal,
                  "锚点参照_m": (round(float(anchor_ref), 4) if anchor_ref is not None else None),
                  "锚点背书复审": endorse}
    if anchor_ref is None:
        fused_info["verdict"] = "review"
        fused_info["退化"] = "无锚点参照，按 auto 复审"
        return thr, "fused", info, fused_info
    if material and bimodal and endorse:
        fused_info["verdict"] = "review"
        return thr, "fused", info, fused_info
    fused_info["verdict"] = "legacy"
    return None, "fused", info, fused_info


# ---------------- 主接口 ----------------
def compute(df: pd.DataFrame, meta: dict, **overrides) -> DrillResult:
    res = DrillResult(method=METHOD_NAME)
    # collect_diag：诊断旁路开关（v1.13），只采集展示用中间量，不改任何计算
    collect_diag = bool(overrides.pop("collect_diag", False))

    # 位移：legacy load_data 语义——线性插值缺测点
    d = df["Displacement_raw"].astype(float).copy()
    if d.isna().any():
        d = d.interpolate(method="linear")
    d = d.values
    if meta.get("feed_direction") == "increase":   # legacy --invert
        d = -d
    t = df["t"]
    tsec = df["tsec"].values

    A = auto_params(d, tsec)
    P = dict(win=overrides.get("win") or A["win"],
             slow_lo=(overrides.get("slow_lo") or A["slow_lo"] * 1000) / 1000,
             slow_hi=(overrides.get("slow_hi") or A["slow_hi"] * 1000) / 1000,
             min_dur=overrides.get("min_dur") or A["min_dur"],
             eps=(overrides.get("eps") or A["eps"] * 1000) / 1000)
    res.params = {**{k: A[k] for k in ("step", "sig_slope", "n_runs")},
                  **P, "overridden": {k: overrides.get(k) is not None for k in OVERRIDABLE}}

    slope, dt_med = window_slope(d, tsec, P["win"])
    state = (slope < -P["slow_lo"]) & (slope > -P["slow_hi"])
    state[np.isnan(slope)] = False
    runs = state_runs(state, tsec, P["min_dur"])
    strokes = merge_strokes(d, runs, P["eps"])

    # ---- 段平均速度复审（默认开启）：整段净速度过快的疑快落/空送/滑移段剔除 ----
    # seg_v_max="fused"（v1.14，生产默认经 registry 注入）：融合决策表自动取舍
    # 复审/legacy 口径，三条件证据记入 params["融合判决"]，单口径输出。
    strokes_pre_review = list(strokes)   # 诊断旁路：保留复审前完整大段集
    svm_req = overrides.get("seg_v_max", "auto")
    fused_info = None
    if isinstance(svm_req, str) and svm_req.lower() == "fused":
        vlim_mm_s, svm_mode, svm_info, fused_info = _fused_review(
            overrides, d, tsec, strokes)
    else:
        vlim_mm_s, svm_mode, svm_info = _resolve_seg_v_max(overrides, d, tsec, strokes)
    res.params.update({"seg_v_max_mm_s": vlim_mm_s, "seg_v_max_mode": svm_mode})
    if fused_info is not None:
        res.params["融合判决"] = fused_info
    dropped = []
    if vlim_mm_s is not None:
        vlim = vlim_mm_s / 1000.0
        kept = []
        for a, b in strokes:
            dt = float(tsec[b] - tsec[a])
            v = (float(d[a]) - float(d[b])) / dt if dt > 0 else np.inf
            if v <= vlim:
                kept.append((a, b))
            else:
                dropped.append((a, b, v))
        strokes = kept
    # ---- 孔内工况分析（只读标识，v1.12）：(P,N) 反相关优先，无通道退化为节奏特征 ----
    # 只标识、不剔除：本块不改变 strokes，结论挂 params 供对照表/孔级聚合使用。
    # v1.14：输入改为「复审前全量 ∩ v≤工况上限」，与结算口径解耦——结算复审的
    # 自动门限会把 3~5 mm/s 的扫孔签名段一并剔掉（38.6-44.4m 因此漏判），而
    # 全量无过滤又让 >5 mm/s 的快落段污染 (P,N) 聚类门（16-22.5m 因此漏判）。
    # 工况识别只看「物理上可能是钻进」的大段：快于工艺上限（默认 5 mm/s，同
    # legacy 工艺先验，可用 cond_v_ceiling 覆盖）的不是钻进、不参与扫孔识别。
    from .contrast import analyze_conditions
    _cond_ceil = float(overrides.get("cond_v_ceiling", 5.0))
    _st = [(a, b) for a, b in strokes_pre_review
           if (d[a] - d[b]) / max(tsec[b] - tsec[a], 1e-9) * 1000.0 <= _cond_ceil]
    if len(_st) >= 2:
        _v = np.array([max((d[a] - d[b]) / max(tsec[b] - tsec[a], 1e-9) * 1000.0, 1e-6)
                       for a, b in _st])
        _gap = np.array([max(tsec[_st[k + 1][0]] - tsec[_st[k][1]], 0.0)
                         for k in range(len(_st) - 1)] + [0.0])
        _dur = np.array([max(tsec[b] - tsec[a], 1e-9) for a, b in _st])
        _feat2 = (_gap / _dur)                       # 间隙停顿/下给时长 = 往复占空
        _feed = np.array([max(d[a] - d[b], 0.0) for a, b in _st])
        # 有 Pressure/Rotation 通道时启用 (P,N) 反相关模式（扫孔=带压慢转拖曳），
        # 否则退化为节奏模式（v, 间隙比）
        _n_rot = None
        if df["Pressure"].notna().any() and df["Rotation"].notna().any():
            _Pv = df["Pressure"].values
            _Nv = df["Rotation"].values
            _n_rot = np.array([np.median(_Nv[a:b + 1]) for a, b in _st])
            _feat2 = np.array([np.median(_Pv[a:b + 1]) for a, b in _st])  # 压力中位
        _an = analyze_conditions(_v, _feat2, _feed, n_rot=_n_rot,
                                 collect_diag=collect_diag)
        res.params["工况分析"] = _an
        if _an["verdict"] == "可疑":
            res.add_warning(_an["report"])

    # ---- 诊断旁路（v1.13）：解剖图/CSV 用中间量，只读不改结算 ----
    if collect_diag:
        drop_set = {(a, b) for a, b, _v in dropped}
        stroke_rows = []
        for k, (a, b) in enumerate(strokes_pre_review):
            dt = float(tsec[b] - tsec[a])
            net = float(d[a] - d[b])
            v = net / dt * 1000.0 if dt > 0 else np.inf
            stroke_rows.append({"段号": k, "开始": str(t.iloc[a]),
                                "结束": str(t.iloc[b]),
                                "t0_s": float(tsec[a]), "t1_s": float(tsec[b]),
                                "时长s": round(dt, 1), "净进尺m": round(net, 4),
                                "段平均速度mm_s": (round(v, 4) if np.isfinite(v) else None),
                                "判决": ("剔除" if (a, b) in drop_set else "计入")})
        res.diag = {
            "slope_mm_s": slope * 1000.0,
            "win": P["win"], "dt_med": dt_med,
            "sig_slope_mm_s": A["sig_slope"],
            "slow_lo_mm_s": P["slow_lo"] * 1000,
            "slow_hi_mm_s": P["slow_hi"] * 1000,
            "moving_hist": A.get("moving_hist"),
            "seg_v_max": {"mode": svm_mode, "thr_mm_s": vlim_mm_s, **svm_info,
                          **({"fused": fused_info} if fused_info else {})},
            "strokes": stroke_rows,
        }

    total = float(sum(d[a] - d[b] for a, b in strokes))
    gross_down = float(-np.diff(d).clip(max=0).sum())
    span = tsec[-1] - tsec[0]
    if span <= 0:      # 时间轴退化（全部重复时间戳）时用样本数×dt 兜底，避免除零
        span = max(len(tsec) * max(dt_med, 1e-6), 1e-9)
    cover = sum(tsec[b] - tsec[a] for a, b in runs) / span

    # 累计曲线（legacy --plot 口径）
    cum = np.zeros(len(d)); acc = 0.0
    for a, b in strokes:
        acc += d[a] - d[b]; cum[b] = acc
    for i in range(1, len(cum)):
        if cum[i] == 0:
            cum[i] = cum[i - 1]

    # 计入掩码与段级清单
    # 显示口径说明：掩码只用于三联图/GUI 的"计入"着色，不参与 total 结算。
    # 段内抬升过程（位移背离给进方向）不着色，避免"抬升被计入"的视觉误导；
    # 每段计入口径仍为整段首末净值 d[a]-d[b]，与掩码着色范围无关。
    mask = np.zeros(len(d), bool)
    rows = []
    for k, (a, b) in enumerate(strokes):
        mask[a:b + 1] = True
        if b > a:
            rising = np.where(np.diff(d[a:b + 1]) > 0)[0]
            mask[a + 1 + rising] = False
        rows.append({"段号": k, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                     "时长s": round(float(tsec[b] - tsec[a]), 1),
                     "起点位移m": round(float(d[a]), 4), "终点位移m": round(float(d[b]), 4),
                     "净值m": round(float(d[a] - d[b]), 4)})

    res.total = total
    res.segments = pd.DataFrame(rows)
    res.mask_included = mask
    res.cumulative = cum

    # 健康度指标与告警（legacy print 部分逐条对应）
    dt_irr = ((np.percentile(np.diff(tsec), 95) - dt_med) / dt_med
              if dt_med > 0 else 0.0)
    warns = []
    n_dup = int((np.diff(tsec) == 0).sum())
    if n_dup:
        warns.append(f"时间戳重复 {n_dup} 个(Δt=0): 疑毫秒被截断，"
                     f"标定与判据可靠性下降，建议检查导出设置")
    if cover < 0.03:
        warns.append("平缓覆盖<3%: 疑方向相反、采样异常；若确认极慢钻进工况，试 win=51")
    if cover > 0.60:
        warns.append("平缓覆盖>60%: 过半记录被判为钻进，疑判据过松，结果可能偏高")
    if dt_irr > 0.5:
        warns.append("采样间隔不规则: 滑窗速度判据可靠性下降")
    if A["n_runs"] < 20:
        warns.append(f"候选段样本过少({A['n_runs']}): eps/参数标定可信度低")
    if dropped:
        drop_m = float(sum(d[a] - d[b] for a, b, _ in dropped))
        n_ratio = len(dropped) / max(len(strokes) + len(dropped), 1)
        m_ratio = drop_m / max(total + drop_m, 1e-9)
        if fused_info is not None and fused_info.get("verdict") == "review" \
                and not fused_info.get("退化"):
            warns.append(f"融合判决执行复审剔除 {len(dropped)} 段(>{vlim_mm_s:.1f} mm/s, 共 "
                         f"{drop_m:.3f} m, 占 {m_ratio:.0%}): 实质差异∧双峰∧锚点背书三条件成立，"
                         f"疑快速空落/滑移/复钻；若属正常快钻进，请关闭复审或调高 seg_v_max")
        else:
            warns.append(f"段平均速度复审剔除 {len(dropped)} 段(>{vlim_mm_s:.1f} mm/s, 共 "
                         f"{drop_m:.3f} m, 占 {m_ratio:.0%}): 疑快速空落/滑移/复钻；"
                         f"若属正常快钻进，请关闭复审或调高 seg_v_max")
        if n_ratio > 0.30 or m_ratio > 0.30:
            warns.append(f"复审剔除占比过高(段数 {n_ratio:.0%}/米数 {m_ratio:.0%}): "
                         f"疑门限过激或该孔存在大量复钻空送，结果须人工复核")
    if fused_info is not None and fused_info.get("verdict") == "legacy" \
            and fused_info.get("删除_m", 0) > 0:
        gates = []
        if not fused_info["实质差异"]:
            gates.append(f"删除量 {fused_info['删除_m']:.3f} m 未达实质阈值 "
                         f"{fused_info['实质阈值_m']:.3f} m")
        if not fused_info["双峰"]:
            gates.append("速度分布非双峰")
        if fused_info["锚点背书复审"] is False:
            gates.append(f"锚点法({fused_info['锚点参照_m']:.3f} m)不背书复审口径")
        warns.append(f"融合判决保留 legacy 口径（不执行速度分布删除）：{'；'.join(gates)}")
    res.health["metrics"] = {
        "平缓段时长占比": round(100 * cover, 1),
        "采样规则性(P95/median-1)": round(dt_irr, 2),
        "候选段数": len(runs), "钻进大段数": len(strokes),
        "段平均速度复审": (("关闭" if svm_mode == "off" else f"融合→{fused_info['verdict']}({svm_mode})")
                        if vlim_mm_s is None
                        else f"{vlim_mm_s:.1f} mm/s({svm_mode})"),
        "复审剔除段数": len(dropped),
        "复审剔除m": round(float(sum(d[a] - d[b] for a, b, _ in dropped)), 3),
        "复审剔除占比": (round(len(dropped) / max(len(strokes) + len(dropped), 1), 3)
                      if dropped else 0.0),
        "(参考)全记录累计下行m": round(gross_down, 3),
        # 往复冗余度（位移可算的扫孔代理信号，v1.12.1）：总下行/净值，干净孔 ≈1.0~1.1
        "往复冗余度(总下行/净值)": round(gross_down / max(total, 1e-6), 2),
        # 大段全量/名义冗余度（v1.14，为压力门控冗余度预留的 params 接口）：
        # 复审前大段合计 / 名义孔深；干净孔 ≈0.94~1.3，扫孔孔段 ≫1（实验见
        # tests/experiment_roundtrip）。判读前提：文件覆盖与标称段一致。
        **({"往复冗余度(大段全量/名义)": round(
            sum(float(d[a] - d[b]) for a, b in strokes_pre_review)
            / float(meta["nominal_depth"]), 3)}
           if meta.get("nominal_depth") else {}),
    }
    res.health["warnings"] = warns
    res.notes = "保守净值口径；结果≠孔深，复钻取心重复计深须班报核销"
    return res
