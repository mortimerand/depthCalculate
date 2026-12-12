# -*- coding: utf-8 -*-
"""孔级工况标识聚合（只读侧信道的汇总出口，v1.12）。

分段结论取自各主法 DrillResult.params["工况分析"]["verdict"]（见
engines/contrast.py），本模块只做聚合与文本化，不做任何计算与结算。

聚合规则（宁漏放不错杀同样适用于标识）：
  分析仪（engines/contrast.py）只产出 正常/可疑 两档；「形态冲突」类状态
  经干净孔实证均为正常结构，不作为异常信号上抛。
  材料性下限（v1.12.1）：可疑证据须嫌疑进尺占比 ≥3% 且 ≥0.05 m 才可参与
  结论升格——微小孤证（如 0.017 m）只作备注，不把孔打成不可判。
  分段结论（同段内交叉印证，孤证不立）：
    可疑  —— 同一分段内 ≥2 个不同主法报可疑（交叉印证）；
    不可判 —— 同段内可疑为孤证（仅 1 个主法报可疑）；
    正常  —— 全部主法正常。
  孔级结论 = 各分段结论的最严档（可疑 > 不可判 > 正常）。
  钻杆长度自动估计（v1.12.1，备注口径）：锚点引擎滞回段进尺的众数
  （0.5~6 m 范围内直方图峰值）≈ 钻杆长度。重扫孔行程不规则，估计
  可靠性下降，仅作备注不挡结算；元数据规范落地后改为按钻机配置。
"""
import numpy as np

from engines.contrast import VERDICT_NORMAL, VERDICT_SUSPECT, VERDICT_UNKNOWN

PRINCIPAL = ["分段位差法", "锚点带宽法", "多参数EDF修复版"]
_RANK = {VERDICT_NORMAL: 0, VERDICT_UNKNOWN: 1, VERDICT_SUSPECT: 2}
# 材料性下限：与 v1.11 过滤层同一组数（max(0.05 m, 3%)），挪作标识升格门槛
MIN_SUSPECT_M = 0.05
MIN_SUSPECT_SHARE = 0.03


def _material(an) -> bool:
    """可疑证据是否过材料性下限（占比 ≥3% 且 ≥0.05 m）。"""
    share = an.get("feed_share")
    sus_m = an.get("suspect_feed_m")
    if share is None or sus_m is None:
        return False
    return share >= MIN_SUSPECT_SHARE and sus_m >= MIN_SUSPECT_M


ROD_GAP_S = 300.0        # 换杆判据：给进段间停顿 > 5 min 视为换杆/取芯
ROD_LEN_RANGE = (0.3, 10.0)  # 合理的单杆净进尺范围（米）


def estimate_rod_length(seg_results) -> dict:
    """从位移数据自动估计钻杆长度（v1.12.1，纯备注口径，不参与结算）。

    原理：换杆（提钻接杆/取芯）在给进段之间留下长停顿；同杆内各位移段
    净值之和 ≈ 该杆净进尺 ≈ 钻杆长度。按段间停顿 > ROD_GAP_S 分杆，
    取各杆净进尺中位数（实测 KZK43 稳定估出 ~2.5 m）。
    重扫孔行程不规则、短孔段样本少，估计可靠性下降，仅作备注输出；
    元数据规范落地后改为按钻机配置（方案文档行动项 #5）。
    返回 {"estimate", "n_rods", "iqr", "note"}。"""
    import pandas as pd
    frames = []
    for sr in seg_results:
        r = sr["results"].get("分段位差法")
        if r is None or r.segments is None or len(r.segments) == 0:
            continue
        frames.append(r.segments)
    if not frames:
        return {"estimate": None, "n_rods": 0, "iqr": None,
                "note": "无位差法段清单，无法估计"}
    seg = pd.concat(frames, ignore_index=True)
    try:
        t0 = pd.to_datetime(seg["开始"], format="mixed")
        t1 = pd.to_datetime(seg["结束"], format="mixed")
    except (ValueError, TypeError):
        return {"estimate": None, "n_rods": 0, "iqr": None,
                "note": "段时间戳无法解析，无法估计"}
    gap = (t0 - t1.shift()).dt.total_seconds().fillna(0)
    gid = (gap > ROD_GAP_S).cumsum()
    adv = seg.groupby(gid)["净值m"].sum()
    adv = adv[(adv >= ROD_LEN_RANGE[0]) & (adv <= ROD_LEN_RANGE[1])]
    if len(adv) < 3:
        return {"estimate": None, "n_rods": int(len(adv)), "iqr": None,
                "note": f"换杆样本不足（{len(adv)} 杆 < 3），无法可靠估计"}
    return {"estimate": round(float(adv.median()), 2),
            "n_rods": int(len(adv)),
            "iqr": (round(float(adv.quantile(0.25)), 2),
                    round(float(adv.quantile(0.75)), 2)),
            "note": (f"{len(adv)} 个换杆间隔净进尺中位数（停顿>{ROD_GAP_S:.0f}s 分杆，"
                     f"IQR {round(float(adv.quantile(0.25)),2)}~"
                     f"{round(float(adv.quantile(0.75)),2)} m）；重扫孔行程不规则，"
                     f"估计可靠性下降，仅作备注")}


def _analysis(results, method):
    r = results.get(method)
    if r is None:
        return None
    return (r.params or {}).get("工况分析")


def segment_verdict(results):
    """单段聚合（同段交叉印证 + 材料性下限）：返回 (结论, 可疑方法证据
    {方法: report}, 可疑方法列表)。可疑需 ≥2 主法交叉印证；孤证（仅 1 法
    可疑）记不可判；未过材料性下限（嫌疑 <3% 或 <0.05 m）的可疑降为正常。"""
    ev, sus = {}, []
    for m in PRINCIPAL:
        an = _analysis(results, m)
        if an is None or an["verdict"] != VERDICT_SUSPECT:
            continue
        if not _material(an):
            continue            # 微小可疑不作异常证据（v1.12.1 材料性下限）
        sus.append(m)
        if an.get("report"):
            ev[m] = an["report"]
    if len(sus) >= 2:
        verdict = VERDICT_SUSPECT
    elif sus:
        verdict = VERDICT_UNKNOWN
    else:
        verdict = VERDICT_NORMAL
    # v1.14：位差法融合判决（实质删除∧双峰∧锚点背书）作为佐证附注进证据链；
    # 不单独成票（与位差法工况分析同源大段集，避免双重计票），不影响结论档位。
    sd = results.get("分段位差法")
    fj = (sd.params or {}).get("融合判决") if sd is not None else None
    if fj and fj.get("verdict") == "review" and fj.get("实质差异") \
            and fj.get("锚点背书复审") and not fj.get("退化"):
        ev["位差法融合判决"] = (f"复审删除 {fj['删除_m']:.3f} m 经三条件背书"
                              f"（实质差异∧双峰∧锚点 {fj['锚点参照_m']:.3f} m 更贴近复审版）")
    return verdict, ev, sus


def hole_verdict(seg_results):
    """孔级聚合：seg_results 为 pipeline 的分段列表。孔级结论 = 各分段
    最严档。返回 {"verdict", "segments": [{孔段, 结论, 证据, 可疑方法}],
    "summary", "suspect_methods": 各分段可疑方法并集}。"""
    seg_rows = []
    suspect_methods = set()
    verdict = VERDICT_NORMAL
    for sr in seg_results:
        meta, results = sr["meta"], sr["results"]
        seg = (f"{meta['segment_a']:g}-{meta['segment_b']:g}"
               if meta.get("segment_a") is not None else meta.get("hole_id", "?"))
        v, ev, sus = segment_verdict(results)
        seg_rows.append({"孔段(m)": seg, "结论": v, "证据": ev, "可疑方法": sus})
        suspect_methods.update(sus)
        if _RANK[v] > _RANK[verdict]:
            verdict = v

    lines = []
    for r in seg_rows:
        if r["结论"] == VERDICT_NORMAL:
            continue
        who = f"（{'、'.join(r['可疑方法'])} 交叉印证）" if r["可疑方法"] else ""
        lines.append(f"  [{r['孔段(m)']}] {r['结论']}{who}")
        for m, rep in r["证据"].items():
            lines.append(f"    - {m}: {rep}")
    if not lines:
        summary = "全部分段各主法工况分析均为正常，无异常工况证据。"
    else:
        summary = ("\n".join(lines))
    return {"verdict": verdict, "segments": seg_rows, "summary": summary,
            "suspect_methods": sorted(suspect_methods),
            "rod_length": estimate_rod_length(seg_results)}


def render_hole_report(hole_id, hole_v):
    """孔级工况标识文本报告（写盘用）。"""
    head = {
        VERDICT_NORMAL: "正常 —— 无异常工况证据",
        VERDICT_SUSPECT: f"可疑 —— {'、'.join(hole_v['suspect_methods'])} "
                         f"≥2 法交叉印证扫孔/复钻签名，建议人工核查",
        VERDICT_UNKNOWN: "不可判 —— 仅个别方法报可疑（孤证不立），"
                         "建议人工核查",
    }[hole_v["verdict"]]
    rl = hole_v.get("rod_length") or {}
    rod_txt = (f"{rl['estimate']} m（{rl['note']}）" if rl.get("estimate")
               else f"无法估计（{rl.get('note', '无段清单')}）")
    lines = [f"孔号: {hole_id}", f"孔级工况标识: {head}",
             f"估计钻杆长度(自动, 备注): {rod_txt}", "", "分段明细:"]
    for r in hole_v["segments"]:
        lines.append(f"  [{r['孔段(m)']}] {r['结论']}")
        for m, rep in r["证据"].items():
            lines.append(f"    - {m}: {rep}")
    lines += ["", "说明: 本标识为只读旁路分析输出，不影响任何方法孔深结算值；"
                  "算法不自动剔除扫孔/复钻数据。"]
    return "\n".join(lines)
