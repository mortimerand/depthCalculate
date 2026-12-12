# -*- coding: utf-8 -*-
"""误差对比 CSV（每孔一张对照表）。

在 baseline 对照表（批量对照表生成.py 输出）基础上新增（设计指导 4.1）：
  - 各法健康度告警原样记录；
  - 缺测/野点覆盖率；
  - 三法离散度(m) = 三法算得值极差；离散度(%) 以「本段最深到达」为分母
    （三引擎累计曲线最大值，纯位移可算，不依赖名义孔深，v1.12.1）：
    ≥10% 标红（人工复核）、3~10% 标黄（抽检）、<3% 共识；
    阈值 3%/10% 为保守暂定值，待班报残差定标（见方案文档行动项 #4）；
  - 判别列固化分级逻辑：
      红/黄分级            → 引擎分歧程度路由人工
      仅两法可用（无多参数）→ EDF 不适用，离散度仅两法口径
保留 baseline 的合计/前段小计行。
"""
import numpy as np
import pandas as pd

from .flagger import segment_verdict

METHODS = ["分段位差法", "分段位差法·legacy", "锚点带宽法", "多参数EDF修复版"]
# 离散度/判别只看主三法；位差法 legacy 为并列参考口径，不参与离散度
PRINCIPAL = ["分段位差法", "锚点带宽法", "多参数EDF修复版"]
DISPERSION_YELLOW_PCT = 3.0   # 暂定：≥3% 标黄（抽检），待班报定标
DISPERSION_RED_PCT = 10.0     # 暂定：≥10% 标红（人工复核），待班报定标
REACH_FLOOR_M = 0.3           # 最深到达过浅时不做百分比分级（分母失真）


def _dispersion(values):
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    return round(max(vals) - min(vals), 3)


def _deepest_reach(results) -> float:
    """本段最深到达 = 各可用主法累计曲线最大值的均值（纯位移口径）。"""
    reaches = []
    for m in PRINCIPAL:
        r = results.get(m)
        if r is None or r.cumulative is None:
            continue
        try:
            arr = np.asarray(r.cumulative, float)
            if np.all(np.isnan(arr)):
                continue
            v = float(np.nanmax(arr))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            reaches.append(v)
    return float(np.mean(reaches)) if reaches else 0.0


def _tier(disp, reach, n_avail, edf_reason=""):
    """分歧分级文本。分母=最深到达（名义孔深不参与，生产可缺省）。"""
    if n_avail < 3:
        if edf_reason:
            return f"EDF无结果: {edf_reason}", None
        return "EDF不适用(无多参数通道)，离散度为两法口径", None
    if disp is None or reach < REACH_FLOOR_M:
        return ("最深到达过浅，不做百分比分级" if disp is not None else ""), None
    pct = 100.0 * disp / reach
    if pct >= DISPERSION_RED_PCT:
        return f"引擎分歧 {pct:.1f}%（≥{DISPERSION_RED_PCT:.0f}% 最深到达）: 人工复核", pct
    if pct >= DISPERSION_YELLOW_PCT:
        return f"引擎分歧 {pct:.1f}%（{DISPERSION_YELLOW_PCT:.0f}~{DISPERSION_RED_PCT:.0f}%）: 抽检", pct
    return "", pct


def build_table(seg_results: list) -> pd.DataFrame:
    """seg_results: [{meta, results: {方法名: DrillResult}}, ...] 按孔深排序。"""
    # v1.14：fused 模式单口径输出，registry 不再产生「分段位差法·legacy」变体，
    # 列按实际出现的方法动态生成（auto/固定门限模式下 legacy 并列列保留）。
    methods = [m for m in METHODS if any(m in sr["results"] for sr in seg_results)]
    rows = []
    for sr in seg_results:
        meta, results = sr["meta"], sr["results"]
        nominal = meta.get("nominal_depth")
        seg = (f"{meta['segment_a']:g}-{meta['segment_b']:g}"
               if meta.get("segment_a") is not None else meta.get("hole_id", "?"))
        row = {"孔段(m)": seg, "名义孔深(m)": nominal}
        vals = []
        warns = []
        for m in methods:
            r = results.get(m)
            v = r.total if r is not None else None
            if m in PRINCIPAL:
                vals.append(v)
            row[f"{m}(m)"] = round(v, 3) if v is not None else None
            row[f"{m}误差(m)"] = round(v - nominal, 3) if (v is not None and nominal) else None
            row[f"{m}误差(%)"] = (round(100 * (v - nominal) / nominal, 1)
                                  if (v is not None and nominal) else None)
            for w in (r.warnings if r is not None else []):
                warns.append(f"{m}: {w}")
        disp = _dispersion(vals)
        n_avail = sum(1 for v in vals if v is not None)
        edf_r = results.get("多参数EDF修复版")
        edf_reason = ""
        if edf_r is not None and edf_r.total is None:
            edf_reason = (edf_r.notes or "").splitlines()[0][:120] if edf_r.notes else "未知原因"
        reach = _deepest_reach(results)
        judge, disp_pct = _tier(disp, reach, n_avail, edf_reason)
        row["三法离散度(m)"] = disp
        row["最深到达(m)"] = round(reach, 3) if reach > 0 else None
        row["离散度(%最深)"] = round(disp_pct, 1) if disp_pct is not None else None
        row["离散度标红"] = bool(disp_pct is not None and disp_pct >= DISPERSION_RED_PCT)
        row["离散度标黄"] = bool(disp_pct is not None and DISPERSION_YELLOW_PCT
                              <= disp_pct < DISPERSION_RED_PCT)
        row["判别"] = judge
        row["缺测覆盖率(%)"] = round(100 * meta.get("mask_missing_pct", 0.0), 2)
        row["野点数"] = meta.get("mask_outlier_count", 0)
        row["健康度告警"] = " | ".join(warns)
        # 工况标识（只读旁路，v1.12）：同段交叉印证的最严档 + 非正常的证据并集
        cf_v, cf_ev, _sus = segment_verdict(results)
        row["工况标识"] = cf_v
        row["工况证据"] = " || ".join(f"{m}: {rep}" for m, rep in cf_ev.items())
        row["方向"] = ("位移减小=给进" if meta.get("feed_direction") == "decrease"
                     else "位移增大=给进")
        rows.append(row)

    # 合计 / 前段小计（剔除末段）——口径同 baseline
    def _agg(label, subset):
        agg = {"孔段(m)": label,
               "名义孔深(m)": round(sum(r["名义孔深(m)"] for r in subset), 4)}
        for m in methods:
            col = [r[f"{m}(m)"] for r in subset if r[f"{m}(m)"] is not None]
            tot = round(sum(col), 3) if col else None
            nom = agg["名义孔深(m)"]
            agg[f"{m}(m)"] = tot
            agg[f"{m}误差(m)"] = round(tot - nom, 3) if tot is not None else None
            agg[f"{m}误差(%)"] = (round(100 * (tot - nom) / nom, 1)
                                 if (tot is not None and nom) else None)
        vals = [agg[f"{m}(m)"] for m in PRINCIPAL]
        agg["三法离散度(m)"] = _dispersion(vals)
        reach = sum(r.get("最深到达(m)") or 0.0 for r in subset)
        agg["最深到达(m)"] = round(reach, 3) if reach > 0 else None
        disp = agg["三法离散度(m)"]
        disp_pct = (round(100.0 * disp / reach, 1)
                    if (disp is not None and reach >= REACH_FLOOR_M) else None)
        agg["离散度(%最深)"] = disp_pct
        agg["离散度标红"] = bool(disp_pct is not None and disp_pct >= DISPERSION_RED_PCT)
        agg["离散度标黄"] = bool(disp_pct is not None and DISPERSION_YELLOW_PCT
                              <= disp_pct < DISPERSION_RED_PCT)
        n_avail = sum(1 for v in vals if v is not None)
        judge, _ = _tier(disp, reach, n_avail)
        agg["判别"] = judge
        agg["缺测覆盖率(%)"] = None
        agg["野点数"] = None
        agg["健康度告警"] = ""
        agg["工况标识"] = ""
        agg["工况证据"] = ""
        agg["方向"] = ""
        return agg

    if rows:
        rows.append(_agg("全段合计", rows))
        if len(rows) > 2:
            rows.append(_agg("前段小计(剔除末段)", rows[:-2]))
    return pd.DataFrame(rows)
