# -*- coding: utf-8 -*-
"""三联主图（每孔段一张，设计指导 4.2）。

面板 1：位移原始曲线 + 三法计入区域对照（分色）；
面板 2：三法累计给进曲线（同图三条线，终值标注）；
面板 3：质量与告警标注（缺测区/野点/通道提示，与 CSV 标红段对应）。
平滑线仅作显示叠加（本版默认无平滑列，若 meta['smoothing'] 存在则叠加）。
"""
import numpy as np
import pandas as pd

METHOD_STYLE = {
    "分段位差法": ("tab:green", "位差法"),
    "分段位差法·legacy": ("tab:brown", "位差法·legacy"),
    "锚点带宽法": ("tab:orange", "锚点法"),
    "多参数EDF修复版": ("tab:purple", "EDF法"),
}


def _setup_chinese_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_segment(df: pd.DataFrame, meta: dict, results: dict,
                 out_png: str = None, figsize=(20, 12), x_window=None):
    """返回 (fig, out_png)。out_png 为 None 时仅返回图对象不落盘。

    x_window: None 画整段；否则传相对该段首的秒区间 (t0_sec, t1_sec)。
    仅做显示层裁剪，不改变 results/total/segments/mask_included 的任何口径；
    面板 2 累计曲线仍保留全局累计值，窗口图只负责放大查看。
    """
    plt = _setup_chinese_font()
    import matplotlib.dates as mdates

    t = df["t"]
    tsec = df["tsec"].values.astype(float)
    d_all = df["Displacement_raw"].values.astype(float)

    if x_window is None:
        pos = np.arange(len(df), dtype=int)
        window_note = ""
        lo = hi = None
    else:
        try:
            w0, w1 = x_window
            w0, w1 = float(w0), float(w1)
        except Exception as e:
            raise ValueError("x_window 需为相对段首秒区间 (t0_sec, t1_sec)") from e
        if not (np.isfinite(w0) and np.isfinite(w1)) or w1 <= w0:
            raise ValueError(f"x_window 非法: {x_window!r}")
        lo = max(w0, float(tsec[0]))
        hi = min(w1, float(tsec[-1]))
        if hi <= lo:
            raise ValueError(f"x_window 与数据无交集: {x_window!r}")
        pos = np.flatnonzero((tsec >= lo) & (tsec <= hi))
        window_note = f" | 窗口 {lo / 60:.2f}–{hi / 60:.2f} min（仅显示放大，非重算）"

    t_plot = t.iloc[pos]
    d_raw = d_all[pos]
    seg_label = (f"{meta.get('hole_id','?')} "
                 f"{meta.get('segment_a','?')}-{meta.get('segment_b','?')} m"
                 if meta.get("segment_a") is not None else meta.get("source_file", ""))

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=figsize, dpi=130, sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1.2]})

    # ---- 面板 1：位移 + 三法计入区域 ----
    ax1.plot(t_plot, d_raw, lw=0.3, color="0.8", zorder=1, label="原始位移")
    for m, (color, label) in METHOD_STYLE.items():
        r = results.get(m)
        if r is None or r.mask_included is None:
            continue
        mask_included = np.asarray(r.mask_included, dtype=bool)[pos]
        idx = np.where(mask_included)[0]
        first = True
        for grp in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(grp) == 0:
                continue
            ax1.plot(t_plot.iloc[grp], d_raw[grp], lw=0.9, color=color,
                     label=f"{label}计入" if first else None, zorder=2)
            first = False
    ax1.set_ylabel("位移 (m)")
    ax1.set_title(f"{seg_label}{window_note}  位移-时间：三法计入区域对照")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)

    # ---- 面板 2：三法累计曲线 ----
    for m, (color, label) in METHOD_STYLE.items():
        r = results.get(m)
        if r is None or r.cumulative is None:
            continue
        cum = np.asarray(r.cumulative, dtype=float)[pos]
        ax2.plot(t_plot, cum, lw=1.0, color=color, label=f"{label} 终值 {r.total:.3f} m")
    ax2.set_ylabel("累计有效给进 (m)")
    if window_note:
        ax2.text(0.01, 0.95, "窗口显示：累计值为全局口径，非窗口重算",
                 transform=ax2.transAxes, fontsize=8, va="top", color="0.25")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(alpha=0.3)

    # ---- 面板 3：质量与告警 ----
    miss = df["mask_missing"].values[pos]
    outl = df["mask_outlier"].values[pos]
    finite_d = d_raw[~np.isnan(d_raw)]
    d_q = np.where(np.isnan(d_raw), np.nanmax(finite_d) if len(finite_d) else 1, d_raw)
    ax3.plot(t_plot, d_q, lw=0.2, color="0.85")
    any_span = False
    for mask, color, label in [(miss, "tab:red", "缺测段"),
                               (outl, "tab:blue", "野点")]:
        idx = np.where(mask)[0]
        first = True
        for grp in np.split(idx, np.where(np.diff(grp) > 1)[0] + 1):
            if len(grp) == 0:
                continue
            ax3.axvspan(t_plot.iloc[grp[0]], t_plot.iloc[grp[-1]], color=color, alpha=0.35,
                        label=label if first else None)
            first = False
            any_span = True
    warns = []
    for m, r in results.items():
        warns += [f"{m}: {w}" for w in r.warnings]
    note = "；".join(warns[:3]) if warns else "无健康度告警"
    if meta.get("channels", {}).get("current_all_zero"):
        note = "电流通道为全零占位列(S0修复判据不生效)；" + note
    ax3.set_title(f"质量标注（红=缺测 蓝=野点）| {note}", fontsize=9)
    ax3.set_yticks([])
    if any_span:
        ax3.legend(loc="upper right", fontsize=8)

    if window_note and (hi - lo) <= 15 * 60:
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    else:
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png)
    return fig, out_png
