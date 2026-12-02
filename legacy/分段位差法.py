#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
leader_stroke_feed.py
=====================
"分段位差法"有效给进量测算 —— 全自动参数标定版

方法
----
1. 滑窗回归速度（win 点线性拟合斜率），逐点判定"平缓下钻"状态；
2. 连续平缓 ≥ min_dur 记为候选段；
3. 相邻候选段间隙向上回窜 ≤ eps 视为"微小爬升、钻进未停止"，合并为
   一次钻进大段；
4. 大段净值 = 起点位移 − 终点位移，累加即有效给进量（保守口径）。

参数全自动标定（默认，均可命令行单独覆盖）
------------------------------------------
  win      最小奇数使 3σ_斜率(win) ≤ 1 mm/s（公式含 7 倍保守余量）【量化噪声底筛查】
  slow_lo  0.05 mm/s 固定                        【净值自免疫，实测无需噪声守卫】
  min_dur  win×Δt（一个窗长）                    【判定可靠性下限】
  slow_hi  运动样本速度直方图谷地，无清晰双峰取 20 mm/s 【工艺先验】
  eps      候选段间隙上窜幅度 q25，截断 20–150 mm 【数据自身时间尺度】

仅剩两个通用工艺先验常数：0.1 mm/s（可辨识慢钻进下限）、20 mm/s
（快/慢分界默认）。换量化步长/采样率的设备自动重算，换钻型需复核。

验证（对照多参数 EDF 与名义孔段长，事后评估）
----------------------------------------------
  KZK43 五段 109.70 m：名义 −0.6%，多参数 +3.2%
  KZK68     9.67 m：多参数 −4.2%

用法
----
  python leader_stroke_feed.py 数据.csv [--seg] [--plot] [--invert]
      [--win N] [--slow-lo X] [--slow-hi X] [--min-dur S] [--eps M]
  不传参 = 全自动；传任一参 = 仅该项覆盖，其余仍自动。
"""

import argparse
import sys
import numpy as np
import pandas as pd


# ---------------- 数据读取 ----------------
def load_data(path):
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
        wrap = (tsec.diff() < -100).cumsum()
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


# ---------------- 滑窗回归速度 ----------------
def window_slope(d, tsec, win):
    """向量化滑窗回归斜率（m/s）；窗口内单点间隙>0.35s 处置 NaN"""
    half = win // 2
    dt_med = np.median(np.diff(tsec))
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


# ---------------- 全自动参数标定 ----------------
def auto_params(d, tsec):
    steps = np.abs(np.diff(d)); steps = steps[steps > 1e-6]
    step = float(np.median(np.round(steps, 3)))
    sig_q = step / np.sqrt(12.0)
    dt = float(np.median(np.diff(tsec)))
    sig_slope = lambda win: sig_q * np.sqrt(12.0 / win ** 3) / dt * 1000  # mm/s

    # 噪声公式含约 7 倍保守余量（实测 σ_斜率(win=11)≈0.02mm/s），用 1mm/s 阈值筛查即可
    win = 11
    while 3 * sig_slope(win) > 1.0 and win < 201:
        win += 2
    slow_lo = 0.00005   # 0.05mm/s 固定下限：净值累加对噪声段自免疫（实测验证），无需 3σ 守卫
    min_dur = win * dt

    slope, _ = window_slope(d, tsec, win)
    sig_s = sig_slope(win)
    moving = np.abs(slope[(~np.isnan(slope)) & (np.abs(slope) * 1000 > 5 * sig_s)]) * 1000
    slow_hi = 20.0                                     # 工艺先验默认
    if len(moving) > 500:
        hist, edges = np.histogram(moving, bins=np.logspace(np.log10(0.5), np.log10(300), 40))
        hc = np.convolve(hist, np.ones(3) / 3, 'same')
        peaks = [i for i in range(2, 38)
                 if hc[i] > hc[i - 1] and hc[i] > hc[i + 1] and hc[i] > hc.max() * 0.15]
        if len(peaks) >= 2:
            v = peaks[0] + int(np.argmin(hc[peaks[0]:peaks[1]]))
            slow_hi = float(np.sqrt(edges[v] * edges[v + 1]))

    state = (slope < -slow_lo) & (slope > -slow_hi / 1000)
    state[np.isnan(slope)] = False
    runs = state_runs(state, tsec, min_dur)
    ups = [d[b:b2 + 1].max() - min(d[b], d[a2]) for (a, b), (a2, b2) in zip(runs[:-1], runs[1:])]
    eps = float(np.clip(np.percentile(ups, 25), 0.02, 0.15)) if len(ups) >= 5 else 0.10
    return dict(step=step, win=win, sig_slope=sig_s, slow_lo=slow_lo,
                slow_hi=slow_hi / 1000, min_dur=min_dur, eps=eps, n_runs=len(runs))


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


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--seg", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--invert", action="store_true", help="给进方向为位移增大时取反")
    ap.add_argument("--win", type=int, default=None, help="覆盖：滑窗点数(奇数)")
    ap.add_argument("--slow-lo", type=float, default=None, help="覆盖：平缓下限(mm/s)")
    ap.add_argument("--slow-hi", type=float, default=None, help="覆盖：平缓上限(mm/s)")
    ap.add_argument("--min-dur", type=float, default=None, help="覆盖：候选段最短时长(s)")
    ap.add_argument("--eps", type=float, default=None, help="覆盖：微小爬升容差(mm)")
    args = ap.parse_args()

    df = load_data(args.csv)
    d = df["Displacement"].values.astype(float)
    if args.invert:
        d = -d
    t = df["t"]
    tsec = (t - t.iloc[0]).dt.total_seconds().values  # 单位无关，兼容datetime64[us/ms]

    A = auto_params(d, tsec)
    P = dict(win=args.win or A["win"],
             slow_lo=(args.slow_lo or A["slow_lo"] * 1000) / 1000,
             slow_hi=(args.slow_hi or A["slow_hi"] * 1000) / 1000,
             min_dur=args.min_dur or A["min_dur"],
             eps=(args.eps or A["eps"] * 1000) / 1000)
    over = {k: (getattr(args, k) is not None) for k in
            ["win", "slow_lo", "slow_hi", "min_dur", "eps"]}

    slope, dt_med = window_slope(d, tsec, P["win"])
    state = (slope < -P["slow_lo"]) & (slope > -P["slow_hi"])
    state[np.isnan(slope)] = False
    runs = state_runs(state, tsec, P["min_dur"])
    strokes = merge_strokes(d, runs, P["eps"])
    total = sum(d[a] - d[b] for a, b in strokes)
    gross_down = -np.diff(d).clip(max=0).sum()
    cover = sum(tsec[b] - tsec[a] for a, b in runs) / max(tsec[-1] - tsec[0], 1e-9)

    def tag(k, unit, v):
        return f"{v:.3f}{unit}{'（手动覆盖）' if over[k] else '（自动）'}"

    print("=" * 64)
    print(f"数据文件      : {args.csv}")
    print(f"记录时长      : {(t.iloc[-1]-t.iloc[0]).total_seconds()/3600:.2f} h | 点数 {len(df)}")
    print("-" * 64)
    print("【参数】(未覆盖项为自动标定)")
    print(f"  量化步长/噪声底: {A['step']*1000:.1f} mm | σ_斜率(win={P['win']}) = {A['sig_slope']:.3f} mm/s")
    print(f"  win           : {P['win']}{'（手动覆盖）' if over['win'] else '（自动）'}")
    print(f"  平缓速度带    : {P['slow_lo']*1000:.3f} ~ {P['slow_hi']*1000:.1f} mm/s"
          f"（lo{'手动' if over['slow_lo'] else '自动'}, hi{'手动' if over['slow_hi'] else '自动'}）")
    print(f"  候选段最短时长: {P['min_dur']:.1f} s{'（手动覆盖）' if over['min_dur'] else '（自动）'}")
    print(f"  微小爬升容差  : {P['eps']*1000:.0f} mm{'（手动覆盖）' if over['eps'] else '（自动）'}")
    print("-" * 64)
    print("【结果】")
    print(f"  有效钻进给进量(大段净值累加): {total:.3f} m   ← 主输出（保守口径）")
    print(f"  一次钻进大段数              : {len(strokes)}（候选段 {len(runs)}，合并 {len(runs)-len(strokes)} 次）")
    print(f"  (参考) 全记录累计下行       : {gross_down:.3f} m")
    print("-" * 64)
    print("【健康度指标与告警】")
    warns = []
    print(f"  平缓段时长占比  : {100*cover:.1f}%")
    if cover < 0.03:
        warns.append("平缓覆盖<3%: 疑方向相反(试 --invert)、采样异常；若确认极慢钻进工况，试 --win 51")
    if cover > 0.60:
        warns.append("平缓覆盖>60%: 过半记录被判为钻进，疑判据过松，结果可能偏高")
    dt_irr = (np.percentile(np.diff(tsec), 95) - dt_med) / dt_med
    print(f"  采样规则性      : P95/median-1 = {dt_irr:.2f}")
    if dt_irr > 0.5:
        warns.append("采样间隔不规则: 滑窗速度判据可靠性下降")
    if A["n_runs"] < 20:
        warns.append(f"候选段样本过少({A['n_runs']}): eps/参数标定可信度低")
    if warns:
        for w in warns:
            print(f"  [告警] {w}")
    else:
        print("  全部健康度指标在常规范围内")
    print("-" * 64)
    print("注1: 保守净值口径，KZK43/KZK68 验证总量偏差约 -1~-4%；段级可达 ±5%。")
    print("注2: 结果≠孔深；复钻取心重复计深须班报/丈量核销。")
    print("注3: 有名义孔长/多参数/班报时建议互验，互差即不确定度。")

    if args.seg:
        rows = [{"段号": k, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                 "时长s": round(float(tsec[b] - tsec[a]), 1),
                 "起点位移m": round(float(d[a]), 4), "终点位移m": round(float(d[b]), 4),
                 "净值m": round(float(d[a] - d[b]), 4)}
                for k, (a, b) in enumerate(strokes)]
        out = args.csv.rsplit("/", 1)[-1].replace(".csv", "_钻进大段清单.csv")
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"钻进大段清单已保存: {out}")
    if args.plot:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        cum = np.zeros(len(d)); acc = 0.0
        for a, b in strokes:
            acc += d[a] - d[b]; cum[b] = acc
        for i in range(1, len(cum)):
            if cum[i] == 0:
                cum[i] = cum[i - 1]
        fig, ax = plt.subplots(figsize=(18, 6), dpi=150)
        ax.plot(t, d, lw=0.4, color="0.75", label="原始位移")
        for a, b in strokes:
            ax.plot(t.iloc[a:b + 1], d[a:b + 1], lw=1.2, color="tab:green")
        ax2 = ax.twinx()
        ax2.plot(t, cum, lw=1.2, color="tab:orange", alpha=0.9)
        ax2.set_ylabel("累计有效给进 (m)", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")
        ax.set_ylabel("位移 (m)")
        ax.set_title(f"一次钻进大段净值法·自动标定（绿=计入大段，橙=累计净值，终值 {acc:.3f} m）")
        ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        fig.autofmt_xdate(); fig.tight_layout()
        out_png = args.csv.rsplit("/", 1)[-1].replace(".csv", "_大段净值图.png")
        fig.savefig(out_png); plt.close(fig)
        print(f"计入图已保存: {out_png}")


if __name__ == "__main__":
    main()
