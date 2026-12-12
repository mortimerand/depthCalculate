# -*- coding: utf-8 -*-
"""算法解剖诊断图（v1.13，只读展示旁路）。

每引擎一张解剖面板 + 每张图底层 CSV：
  分段位差法  4 联：①段速分布直方图(复审门限标定) ②段进尺-段速散点
                    ③滑窗回归速度-时间(判据带/噪声底) ④运动点速度直方图(slow_hi 标定)
  锚点带宽法  2 联：⑤锚点轨迹+事件分类 ⑥事件量-时间散点+核销区
  多参数EDF   2 联：⑦(P,N)/节奏聚类散点(工况五道门) ⑧循环段进尺判决条形图(llim 硬上限)

所有数据取自 DrillResult.diag 与 params["工况分析"]["_diag"]（引擎
collect_diag=True 时采集），本模块不做任何重算，判决着色与引擎最终
strokes/events/kept 完全一致。
"""
import os

import numpy as np
import pandas as pd

from outputs.plot import _setup_chinese_font

VERDICT_COLOR = {"计入": "tab:green", "剔除": "tab:red"}
KIND_STYLE = {"eff": ("tab:green", "有效给进", 6),
              "fast": ("tab:orange", "快速到位(剔)", 8),
              "lift": ("tab:blue", "回退抬升", 6),
              "susp": ("tab:red", "可疑给进(核销)", 10),
              "credit": ("tab:cyan", "误伤加回", 10)}


def _seg_label(meta):
    return (f"{meta.get('hole_id','?')} {meta.get('segment_a','?')}-"
            f"{meta.get('segment_b','?')} m" if meta.get("segment_a") is not None
            else os.path.basename(str(meta.get("source_file", ""))))


def _log_hist_ax(ax, edges, counts, color, label=None, alpha=0.75):
    """对数 x 轴直方图（按 bin 宽度画矩形，与 np.histogram 口径一致）。"""
    widths = np.diff(edges)
    ax.bar(edges[:-1], counts, width=widths, align="edge",
           color=color, alpha=alpha, edgecolor="0.3", lw=0.3, label=label)
    ax.set_xscale("log")


# ---------------- 位差法面板（图①②③④） ----------------
def _panel_segdiff(df, meta, res, out_png):
    plt = _setup_chinese_font()
    diag = res.diag
    tsec = df["tsec"].values.astype(float)
    strokes = pd.DataFrame(diag["strokes"])
    svm = diag["seg_v_max"]
    thr = svm.get("thr_mm_s")
    kept = strokes[strokes["判决"] == "计入"]
    dropped = strokes[strokes["判决"] == "剔除"]
    drop_m = float(dropped["净进尺m"].sum()) if len(dropped) else 0.0

    fig, axes = plt.subplots(2, 2, figsize=(20, 11), dpi=130)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # ③ 滑窗回归速度-时间：判据带 + 噪声底 + 大段判决着色（着色描在曲线上）
    slope = np.asarray(diag["slope_mm_s"], float)
    ax1.plot(tsec / 60, slope, lw=0.25, color="0.75", zorder=1,
             label="滑窗回归速度")
    lo, hi = diag["slow_lo_mm_s"], diag["slow_hi_mm_s"]
    ax1.axhspan(-hi, -lo, color="tab:green", alpha=0.12, zorder=0,
                label=f"钻进判据带 ({-hi:.3g}~{-lo:.3g} mm/s)")
    sig3 = 3 * diag["sig_slope_mm_s"]
    ax1.axhline(-sig3, color="tab:purple", ls=":", lw=1.0,
                label=f"噪声底 3σ={sig3:.3g} mm/s (win={diag['win']})")
    for verdict, color in (("计入", "tab:green"), ("剔除", "tab:red")):
        sub = strokes[strokes["判决"] == verdict]
        first = True
        for _, r in sub.iterrows():
            m = (tsec >= r["t0_s"]) & (tsec <= r["t1_s"])
            if m.any():
                ax1.plot(tsec[m] / 60, slope[m], lw=0.8, color=color, zorder=2,
                         label=(f"{verdict}大段" if first else None))
                first = False
    ax1.axhline(0, color="0.2", lw=0.5)
    finite = slope[np.isfinite(slope)]
    y0 = min(np.percentile(finite, 0.3), -hi * 1.15, -sig3 * 1.6)
    y1 = max(np.percentile(finite, 99.7), 0.5)
    ax1.set_ylim(y0, y1)
    ax1.set_xlabel("时间 (min，相对段首)")
    ax1.set_ylabel("速度 (mm/s)")
    ax1.set_title("③ 滑窗回归速度：判据带/噪声底/大段判决（绿=计入 红=剔除）",
                  fontsize=10)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.3)

    # ① 段速分布直方图：复审门限标定过程
    v_all = strokes["段平均速度mm_s"].astype(float).values
    v_pos = v_all[np.isfinite(v_all) & (v_all > 0)]
    hist = svm.get("hist")
    if hist is not None:
        edges = np.asarray(hist["edges"], float)
    else:
        edges = np.logspace(np.log10(0.5), np.log10(300), 40)
    for sub, color in ((kept, "tab:green"), (dropped, "tab:red")):
        vv = sub["段平均速度mm_s"].astype(float).values
        vv = vv[np.isfinite(vv) & (vv > 0)]
        if len(vv):
            cnt, _ = np.histogram(vv, bins=edges)
            _log_hist_ax(ax2, edges, cnt, color,
                         label=f"{sub['判决'].iloc[0]} {len(sub)} 段", alpha=0.6)
    if svm.get("thr_valley") is not None and svm.get("mode") in ("auto", "fused"):
        ax2.axvline(svm["thr_valley"], color="tab:blue", ls="--", lw=1.0,
                    label=f"双峰谷 {svm['thr_valley']:.2f}")
    if svm.get("thr_box") is not None and svm.get("mode") in ("auto", "fused"):
        ax2.axvline(min(svm["thr_box"], 300), color="tab:orange", ls="--", lw=1.0,
                    label=f"Tukey fence {svm['thr_box']:.2f}")
    if thr is not None:
        ax2.axvline(thr, color="tab:red", lw=1.8,
                    label=f"生效门限 {thr:.2f} mm/s ({svm.get('mode')})")
    fused = svm.get("fused")
    fused_txt = ""
    if fused:
        gates = (f"实质{'✓' if fused['实质差异'] else '✗'} "
                 f"双峰{'✓' if fused['双峰'] else '✗'} "
                 f"锚点背书{'✓' if fused['锚点背书复审'] else '✗'}")
        verdict_cn = "执行复审删除" if fused["verdict"] == "review" else "保留 legacy（不删）"
        if fused.get("退化"):
            verdict_cn += "·无锚点参照退化auto"
        thr_eval = fused.get("评估门限mm_s")
        if fused["verdict"] == "legacy" and thr_eval is not None:
            ax2.axvline(thr_eval, color="tab:red", lw=1.2, ls=":",
                        label=f"评估门限 {thr_eval:.2f}（未生效）")
        fused_txt = f"｜融合判决: {verdict_cn} [{gates}]"
    ax2.set_xlabel("大段平均速度 (mm/s，对数轴)")
    ax2.set_ylabel("段数")
    ax2.set_title(f"① 段速分布与复审门限：剔 {len(dropped)} 段共 {drop_m:.3f} m"
                  f"（门限=双峰谷∩Tukey，截断3~20）{fused_txt}", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # ② 段进尺-段速散点
    for sub, color in ((kept, "tab:green"), (dropped, "tab:red")):
        if len(sub):
            ax3.scatter(sub["段平均速度mm_s"], sub["净进尺m"],
                        s=np.clip(sub["时长s"], 5, 300), c=color, alpha=0.65,
                        edgecolor="0.3", lw=0.3,
                        label=f"{sub['判决'].iloc[0]} ({len(sub)} 段, "
                              f"{sub['净进尺m'].sum():.3f} m)")
    if thr is not None:
        ax3.axvline(thr, color="tab:red", lw=1.5, ls="--",
                    label=f"门限 {thr:.2f} mm/s")
    elif fused and fused.get("评估门限mm_s") is not None:
        ax3.axvline(fused["评估门限mm_s"], color="tab:red", lw=1.2, ls=":",
                    label=f"评估门限 {fused['评估门限mm_s']:.2f}（融合未生效）")
    ax3.set_xscale("log")
    ax3.set_xlabel("大段平均速度 (mm/s，对数轴)")
    ax3.set_ylabel("大段净进尺 (m)")
    ax3.set_title("② 段进尺-段速散点（点大小=时长）：被剔段的形态一览", fontsize=10)
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    # ④ 运动点速度直方图：slow_hi 标定
    mh = diag.get("moving_hist")
    if mh is not None:
        edges = np.asarray(mh["edges"], float)
        _log_hist_ax(ax4, edges, np.asarray(mh["counts"], float),
                     "tab:gray", label=f"运动点 |slope| (n={mh['n_moving']})")
        for pk in mh["peaks"]:
            ax4.plot(np.sqrt(edges[pk] * edges[pk + 1]), mh["counts"][pk],
                     marker="v", color="tab:blue", ms=8, zorder=5)
        if mh.get("valley_idx") is not None:
            vi = mh["valley_idx"]
            ax4.axvline(np.sqrt(edges[vi] * edges[vi + 1]), color="tab:blue",
                        ls="--", lw=1.0, label="双峰谷")
        ax4.axvline(diag["slow_hi_mm_s"], color="tab:red", lw=1.8,
                    label=f"slow_hi={diag['slow_hi_mm_s']:.3g} mm/s")
    else:
        ax4.text(0.5, 0.5, "运动点样本不足（≤500），slow_hi 退化 20 mm/s",
                 transform=ax4.transAxes, ha="center", va="center")
        ax4.set_xscale("log")
    ax4.set_xlabel("运动点速度 (mm/s，对数轴)")
    ax4.set_ylabel("点数")
    ax4.set_title("④ 钻进/非钻进速度分界 slow_hi 的标定分布（▼=峰）", fontsize=10)
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.3)

    fig.suptitle(f"{_seg_label(meta)} 位差法解剖 | 计入 "
                 f"{len(kept)} 段 {float(kept['净进尺m'].sum()):.3f} m，"
                 f"剔除 {len(dropped)} 段 {drop_m:.3f} m，total={res.total:.3f} m",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# ---------------- 锚点法面板（图⑤⑥） ----------------
def _panel_anchor(df, meta, res, out_png):
    plt = _setup_chinese_font()
    diag = res.diag
    tsec = df["tsec"].values.astype(float)
    d = df["Displacement_raw"].astype(float)
    if d.isna().any():
        d = d.interpolate(method="linear")
    d = d.values
    if meta.get("feed_direction") == "increase":
        d = -d
    anchors = np.asarray(diag["anchors"], float)
    band = diag["band"]
    ev = diag["events"]
    ev_i = np.asarray(ev["i"], int)
    ev_amt = np.asarray(ev["amt"], float)
    ev_kind = np.asarray(ev["kind"], dtype=object)
    t_min = tsec / 60.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 11), dpi=130, sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})

    # ⑤ 位移 + 锚点轨迹 + 带宽包络 + 事件分类
    ax1.plot(t_min, d, lw=0.3, color="0.8", zorder=1, label="位移(给进向)")
    ax1.plot(t_min, anchors, lw=0.7, color="tab:purple", zorder=2,
             label=f"锚点轨迹 (band=5×step={band*1000:.2f} mm)")
    ax1.fill_between(t_min, anchors - band, anchors + band,
                     color="tab:purple", alpha=0.10, zorder=1, label="锚点带宽")
    for kind, (color, label, ms) in KIND_STYLE.items():
        m = ev_kind == kind
        if m.any():
            ax1.scatter(t_min[ev_i[m]], d[ev_i[m]], s=ms, c=color, zorder=3,
                        label=f"{label} ×{int(m.sum())}", edgecolor="none")
    ax1.set_ylabel("位移 (m，给进方向为负)")
    ax1.set_title("⑤ 锚点追踪：位移突破带宽→事件分类（给进/快速/抬升/核销/加回）",
                  fontsize=10)
    ax1.legend(fontsize=8, loc="upper left", ncol=2)
    ax1.grid(alpha=0.3)

    # ⑥ 事件量-时间散点 + 扰动核销区
    for kind, (color, label, ms) in KIND_STYLE.items():
        m = ev_kind == kind
        if m.any():
            ax2.scatter(t_min[ev_i[m]], ev_amt[m] * 1000, s=ms * 2, c=color,
                        label=f"{label} ×{int(m.sum())}", edgecolor="none",
                        alpha=0.8)
    for za, zb in diag["zones"]:
        ax2.axvspan(za / 60, zb / 60, color="tab:red", alpha=0.08, lw=0)
    if diag["zones"]:
        ax2.plot([], [], color="tab:red", alpha=0.3, lw=6,
                 label=f"扰动核销区 ×{len(diag['zones'])} (cgap={diag['cgap']:.0f}s)")
    ax2.axhline(diag["step"] * 1000, color="0.4", ls=":", lw=1.0,
                label=f"量化步长 {diag['step']*1000:.2f} mm")
    ax2.set_xlabel("时间 (min，相对段首)")
    ax2.set_ylabel("事件量 (mm)")
    ax2.set_yscale("log")
    ax2.set_title(f"⑥ 事件量级分布：v_fast={diag['v_fast_mm_s']:.2f} / "
                  f"v_settle={diag['v_settle_mm_s']:.2f} mm/s 为快慢分界", fontsize=10)
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)

    hm = res.health.get("metrics", {})
    fig.suptitle(f"{_seg_label(meta)} 锚点法解剖 | 累计给进 "
                 f"{hm.get('口径1_累计给进量m', '?')} m，有效 {res.total:.3f} m，"
                 f"剔除占比 {hm.get('剔除占比', '?')}%", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def _short_verdict(an):
    """图题用一句话结论：档位 + 关键量化指标。"""
    parts = [f"结论: {an.get('verdict','?')}"]
    if an.get("minor_frac") is not None:
        parts.append(f"少簇 {an['minor_frac']:.0%}")
    if an.get("p_ratio") is not None:
        parts.append(f"压力比 {an['p_ratio']}×")
    if an.get("n_ratio") is not None:
        parts.append(f"转速比 {an['n_ratio']:.0%}")
    if an.get("suspect_feed_m") is not None:
        parts.append(f"嫌疑 {an['suspect_feed_m']} m")
    return " | ".join(parts)


def _gates_text(an):
    import textwrap
    gates = [f"少簇占比: {an.get('minor_frac')}",
             f"P 中位: {an.get('p_median')}",
             f"压力比: {an.get('p_ratio')} (门 ≥3×)",
             f"N 中位: {an.get('n_median')}",
             f"转速比: {an.get('n_ratio')} (门 <0.7)",
             f"嫌疑进尺: {an.get('suspect_feed_m')} m (占比 {an.get('feed_share')})"]
    lines = [g for g in gates if not g.endswith("None")]
    if an.get("report"):
        lines.append(textwrap.fill(an["report"], 34))
    return "\n".join(lines)


# ---------------- (P,N)/节奏聚类散点（图⑦，三引擎共用） ----------------
def _panel_contrast(df, meta, res, out_png, engine_label):
    """工况分析仪聚类散点：数据点 + 两簇着色 + 五道门实测值。"""
    plt = _setup_chinese_font()
    an = (res.params or {}).get("工况分析") or {}
    diag = an.get("_diag")
    pn = an.get("mode") == "(P,N)"
    ok = np.asarray(diag["ok"], bool)
    feat2 = np.asarray(diag["feat2"], float)
    feed = np.asarray(diag["feed"], float)
    x = np.asarray(diag["n_rot"], float) if pn else np.asarray(diag["v"], float)
    x_name = "转速中位 (r/min)" if pn else "单元给进速度 (mm/s)"
    y_name = "压力中位 (MPa)" if pn else "间隙停顿/段时长"
    lab, idx = diag.get("lab"), diag.get("idx")

    fig, ax = plt.subplots(figsize=(12, 9), dpi=130)
    size = 20 + 200 * (feed / max(feed.max(), 1e-9))
    if lab is not None and idx is not None:
        minor = diag.get("minor_id")
        colors = {minor: "tab:red", 1 - minor: "tab:green"}
        names = {minor: "少簇(嫌疑侧)", 1 - minor: "主簇(基准侧)"}
        for c in (0, 1):
            m = np.zeros(len(x), bool)
            m[idx[lab == c]] = True
            ax.scatter(x[m], feat2[m], s=size[m], c=colors[c], alpha=0.7,
                       edgecolor="0.3", lw=0.3,
                       label=f"{names[c]} ×{int(m.sum())}")
    else:
        ax.scatter(x[ok], feat2[ok], s=size[ok], c="tab:gray", alpha=0.7,
                   edgecolor="0.3", lw=0.3, label=f"有效单元 ×{int(ok.sum())}")
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.text(0.02, 0.98, _gates_text(an), transform=ax.transAxes, fontsize=9,
            va="top", bbox=dict(boxstyle="round", fc="0.97", ec="0.7"))
    ax.set_title(f"{_seg_label(meta)} {engine_label} 工况单元聚类 {an.get('mode','')} | "
                 f"{_short_verdict(an)}", fontsize=10)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# ---------------- EDF 面板（图⑦+循环段判决条形图） ----------------
def _panel_edf(df, meta, res, out_png):
    plt = _setup_chinese_font()
    diag = res.diag
    cyc = pd.DataFrame(diag["cycles"])
    color_map = {"计入": "tab:green", "过短剔除": "tab:orange",
                 "候选": "0.6", "边界剔除": "tab:red"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8), dpi=130,
                                   gridspec_kw={"width_ratios": [3, 2]})
    # 循环段进尺判决
    xpos = np.arange(len(cyc))
    for verdict, color in color_map.items():
        m = cyc["判决"] == verdict
        if m.any():
            ax1.bar(xpos[m], cyc.loc[m, "进尺m"], color=color, alpha=0.8,
                    label=f"{verdict} ×{int(m.sum())}")
    ax1.axhline(diag["llim"], color="tab:red", ls="--", lw=1.5,
                label=f"llim={diag['llim']} m 行程硬上限")
    ax1.axhline(diag["lmin"], color="tab:orange", ls=":", lw=1.2,
                label=f"lmin={diag['lmin']} m")
    ax1.set_xlabel("切分子段序号")
    ax1.set_ylabel("段进尺 (m)")
    ax1.set_title("⑧ EDF 循环段判决：llim 硬上限切掉超行程段", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # ⑦ (P,N) 聚类（EDF 必有通道）
    an = (res.params or {}).get("工况分析") or {}
    cd = an.get("_diag")
    if cd is not None:
        ok = np.asarray(cd["ok"], bool)
        feat2 = np.asarray(cd["feat2"], float)
        n_rot = np.asarray(cd["n_rot"], float)
        feed = np.asarray(cd["feed"], float)
        lab, idx = cd.get("lab"), cd.get("idx")
        size = 20 + 200 * (feed / max(feed.max(), 1e-9))
        if lab is not None and idx is not None:
            minor = cd.get("minor_id")
            for c, color, name in ((minor, "tab:red", "少簇(嫌疑侧)"),
                                   (1 - minor, "tab:green", "主簇(基准侧)")):
                m = np.zeros(len(n_rot), bool)
                m[idx[lab == c]] = True
                ax2.scatter(n_rot[m], feat2[m], s=size[m], c=color, alpha=0.7,
                            edgecolor="0.3", lw=0.3, label=f"{name} ×{int(m.sum())}")
        else:
            ax2.scatter(n_rot[ok], feat2[ok], s=size[ok], c="tab:gray",
                        alpha=0.7, label=f"有效单元 ×{int(ok.sum())}")
        ax2.set_xlabel("转速中位 (r/min)")
        ax2.set_ylabel("压力中位 (MPa)")
        ax2.text(0.02, 0.02, _gates_text(an), transform=ax2.transAxes,
                 fontsize=8, va="bottom",
                 bbox=dict(boxstyle="round", fc="0.97", ec="0.7"))
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "无工况分析诊断数据", transform=ax2.transAxes,
                 ha="center", va="center")
    ax2.set_title(f"⑦ 工况单元 (P,N) 聚类 | {_short_verdict(an)}", fontsize=10)
    ax2.grid(alpha=0.3)

    hm = res.health.get("metrics", {})
    fig.suptitle(f"{_seg_label(meta)} EDF解剖 | 有效钻进段 {hm.get('有效钻进段','?')}，"
                 f"total={res.total:.3f} m，纯钻时间占比 {hm.get('纯钻时间占比','?')}%",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# ---------------- CSV 导出 ----------------
def _write_csvs(df, meta, results, out_dir, base):
    """每张解剖图的底层数据 CSV（第三方可用 Excel/Origin 复画）。"""
    paths = []
    tsec = df["tsec"].values.astype(float)

    sd = results.get("分段位差法")
    if sd is not None and sd.diag:
        p = os.path.join(out_dir, f"{base}_诊断_位差法_大段清单.csv")
        cols = ["段号", "开始", "结束", "时长s", "净进尺m", "段平均速度mm_s", "判决"]
        pd.DataFrame(sd.diag["strokes"])[cols].to_csv(
            p, index=False, encoding="utf-8-sig")
        paths.append(p)
        p = os.path.join(out_dir, f"{base}_诊断_位差法_滑窗速度.csv")
        pd.DataFrame({"t": df["t"].values, "tsec": tsec,
                      "slope_mm_s": np.asarray(sd.diag["slope_mm_s"], float)}
                     ).to_csv(p, index=False, encoding="utf-8-sig")
        paths.append(p)

    an = results.get("锚点带宽法")
    if an is not None and an.diag:
        ev = an.diag["events"]
        p = os.path.join(out_dir, f"{base}_诊断_锚点法_事件清单.csv")
        pd.DataFrame({"t": df["t"].values[np.asarray(ev["i"], int)],
                      "事件量m": ev["amt"], "类别": ev["kind"]}
                     ).to_csv(p, index=False, encoding="utf-8-sig")
        paths.append(p)

    ed = results.get("多参数EDF修复版")
    if ed is not None and ed.diag:
        p = os.path.join(out_dir, f"{base}_诊断_EDF_循环段清单.csv")
        pd.DataFrame(ed.diag["cycles"]).to_csv(p, index=False, encoding="utf-8-sig")
        paths.append(p)

    for name, r in results.items():
        cd = ((r.params or {}).get("工况分析") or {}).get("_diag")
        if cd is None:
            continue
        tag = {"分段位差法": "位差法", "锚点带宽法": "锚点法",
               "多参数EDF修复版": "EDF"}.get(name, name)
        lab = cd.get("lab")
        lab_full = np.full(len(np.asarray(cd["ok"])), "", dtype=object)
        if lab is not None and cd.get("idx") is not None:
            lab_full[cd["idx"]] = np.where(np.asarray(lab) == cd.get("minor_id"),
                                           "少簇", "主簇")
        p = os.path.join(out_dir, f"{base}_诊断_{tag}_工况单元.csv")
        pd.DataFrame({
            "有效": np.asarray(cd["ok"], bool),
            "簇": lab_full,
            "单元速度mm_s": np.asarray(cd["v"], float),
            "特征2": np.asarray(cd["feat2"], float),
            "计入进尺m": np.asarray(cd["feed"], float),
            "转速中位": (np.asarray(cd["n_rot"], float)
                       if cd.get("n_rot") is not None else np.nan),
        }).to_csv(p, index=False, encoding="utf-8-sig")
        paths.append(p)
    return paths


# ---------------- 入口 ----------------
def render_segment_diagnostics(df, meta, results, out_dir, base):
    """渲染一个分段的三引擎解剖面板 + 底层 CSV，返回生成文件路径列表。

    仅消费 DrillResult.diag 非空的结果（引擎 collect_diag=True 时）；
    无 diag 的引擎（不适用/异常/legacy 变体）自动跳过。
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    sd = results.get("分段位差法")
    if sd is not None and sd.diag:
        paths.append(_panel_segdiff(df, meta, sd,
                                    os.path.join(out_dir, f"{base}_解剖_位差法.png")))
    an = results.get("锚点带宽法")
    if an is not None and an.diag:
        paths.append(_panel_anchor(df, meta, an,
                                   os.path.join(out_dir, f"{base}_解剖_锚点法.png")))
    ed = results.get("多参数EDF修复版")
    if ed is not None and ed.diag:
        paths.append(_panel_edf(df, meta, ed,
                                os.path.join(out_dir, f"{base}_解剖_EDF.png")))
    # 位差法/锚点法的工况聚类散点（EDF 的已内嵌在其面板中）
    for name, tag in (("分段位差法", "位差法"), ("锚点带宽法", "锚点法")):
        r = results.get(name)
        if r is not None and ((r.params or {}).get("工况分析") or {}).get("_diag"):
            paths.append(_panel_contrast(
                df, meta, r, os.path.join(out_dir, f"{base}_解剖_{tag}_工况聚类.png"),
                engine_label=tag))
    paths += _write_csvs(df, meta, results, out_dir, base)
    return paths
