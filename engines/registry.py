# -*- coding: utf-8 -*-
"""三法注册表：供批量层/GUI 统一调度。

- applicable(meta, df)：方法适用性（EDF 需多参数通道）
- compute_all(df, meta, overrides=None)：跑全部适用方法，
  不适用/异常的方法返回 total=None 的结构化结果，不打断其他方法。
"""
import traceback

from .base import DrillResult, EngineNotApplicable
from . import segdiff, anchor, edf

ENGINES = {
    segdiff.METHOD_NAME: segdiff,
    anchor.METHOD_NAME: anchor,
    edf.METHOD_NAME: edf,
}


def applicable(engine, df, meta) -> tuple:
    """返回 (ok, reason)。"""
    if engine is edf:
        rot_ok = df["Rotation"].notna().any()
        pre_ok = df["Pressure"].notna().any()
        if not (rot_ok and pre_ok):
            return False, "缺少 Rotation/Pressure 通道，本方法不适用"
    return True, ""


def compute_all(df, meta, overrides: dict = None, collect_diag: bool = False) -> dict:
    """overrides: {方法名: {参数名: 值}}。返回 {方法名: DrillResult}。

    collect_diag=True 时令各引擎采集诊断中间量（v1.13，结果挂 DrillResult.diag，
    供 diagnostics/ 解剖图使用）；默认 False，行为与 v1.12 完全一致。

    v1.14：锚点法先行结算，其 total 作为位差法融合判决（seg_v_max="fused"，
    生产默认）的背书参照注入；用户显式指定 seg_v_max 时尊重选择、不注入。
    """
    overrides = overrides or {}
    results = {}

    def _run(name, engine, ov):
        ok, reason = applicable(engine, df, meta)
        if not ok:
            r = DrillResult(method=name, total=None, notes=reason)
            r.add_warning(reason)
            return r
        try:
            return engine.compute(df, meta, collect_diag=collect_diag, **ov)
        except EngineNotApplicable as e:
            r = DrillResult(method=name, total=None, notes=str(e))
            r.add_warning(str(e))
            return r
        except Exception:
            r = DrillResult(method=name, total=None,
                            notes="运行异常: " + traceback.format_exc(limit=3))
            r.add_warning("方法运行异常，详见 notes")
            return r

    # 锚点先行（融合判决背书参照）
    results[anchor.METHOD_NAME] = _run(anchor.METHOD_NAME, anchor,
                                       dict(overrides.get(anchor.METHOD_NAME, {})))
    anchor_ref = results[anchor.METHOD_NAME].total

    for name, engine in ENGINES.items():
        if name == anchor.METHOD_NAME:
            continue
        ov = dict(overrides.get(name, {}))
        if engine is segdiff:
            if "seg_v_max" not in ov:
                ov["seg_v_max"] = "fused"      # v1.14 生产默认：融合决策表
            if str(ov.get("seg_v_max")).lower() == "fused" \
                    and "fused_anchor_ref_m" not in ov and anchor_ref is not None:
                ov["fused_anchor_ref_m"] = float(anchor_ref)   # 背书参照注入
        results[name] = _run(name, engine, ov)

    out = {name: results[name] for name in ENGINES}   # 保持输出键序与历史一致
    out = _seg_review_fallback(df, meta, overrides, out, collect_diag=collect_diag)
    out = _seg_dual_caliber(df, meta, overrides, out)
    return out


def _seg_dual_caliber(df, meta, overrides, out):
    """位差法双口径并列输出：复审版（主结果）+ legacy 关闭版（并列参考）。

    不同孔段污染机制不同（快落污染型需复审开启剔除高速簇；真实快钻/慢速
    虚增型关闭复审更贴合描述孔深），哪个口径更合适因段而异。v1.14 起默认
    seg_v_max="fused"，由融合决策表（实质差异∧双峰∧锚点背书）自动取舍、
    单口径输出+证据留痕，本函数在 fused 模式下退役（不再并列 legacy 变体）；
    仅 auto/固定门限模式下维持并列对照。用户显式选择「关闭」时主结果即
    legacy 口径，不再重复输出变体。
    """
    sd = out.get(segdiff.METHOD_NAME)
    an = out.get(anchor.METHOD_NAME)
    if sd is None or sd.total is None:
        return out
    if sd.params.get("seg_v_max_mode") == "fused":
        return out   # v1.14：融合已自动取舍，单口径输出，退役并列
    ov = dict((overrides or {}).get(segdiff.METHOD_NAME, {}))
    if ov.get("seg_v_max", "auto") is False:
        return out   # 用户已选关闭，主结果就是 legacy 口径
    try:
        legacy = segdiff.compute(df, meta, **{**ov, "seg_v_max": False})
    except Exception:
        return out
    # 辅助裁量（锚点参考距）已按用户要求注释掉：两版与锚点法的互差不随结果输出，
    # 裁量完全由人工对照四列数值自行进行。
    # if an is not None and an.total is not None:
    #     sd.params["锚点参考距(m)"] = round(abs(float(sd.total) - float(an.total)), 3)
    #     legacy.params["锚点参考距(m)"] = round(abs(float(legacy.total) - float(an.total)), 3)
    # 紧跟主结果插入 legacy 变体，保持对照表行序与图例相邻
    rebuilt = {}
    for k, v in out.items():
        rebuilt[k] = v
        if k == segdiff.METHOD_NAME:
            rebuilt["分段位差法·legacy"] = legacy
    return rebuilt


def _seg_review_fallback(df, meta, overrides, out, collect_diag: bool = False):
    """分布标定过激回退（位差法 × 锚点法互差校验）。

    段平均速度复审用 auto 分布标定后，若剔除段数占比 >30%（快落段占比高的
    信号）且与锚点带宽法互差 > 名义孔深 20%（独立第三法不背书），说明双峰谷
    标定过激，回退到固定 5 mm/s 重算位差法；互差小则保留分布标定结果。

    v1.14：fused 模式下本机制退役（融合决策表的实质门+锚点背书天然覆盖
    标定过激情形，且留判决证据）；下方 mode!="auto" 的守卫使其自动跳过。
    """
    sd = out.get(segdiff.METHOD_NAME)
    an = out.get(anchor.METHOD_NAME)
    if (sd is None or an is None or sd.total is None or an.total is None
            or sd.params.get("seg_v_max_mode") != "auto"):
        return out
    drop_ratio = (sd.health.get("metrics", {}) or {}).get("复审剔除占比", 0) or 0
    nominal = meta.get("nominal_depth")
    if not nominal:
        return out
    mutual = abs(float(sd.total) - float(an.total)) / float(nominal)
    if drop_ratio > 0.30 and mutual > 0.20:
        ov = dict((overrides or {}).get(segdiff.METHOD_NAME, {}))
        ov["seg_v_max"] = 5.0
        r = segdiff.compute(df, meta, collect_diag=collect_diag, **ov)
        r.add_warning(f"分布标定剔除占比 {drop_ratio:.0%} 且与锚点法互差 {mutual:.0%} 过大，"
                      f"疑门限过激，已回退固定 5 mm/s 重算")
        out[segdiff.METHOD_NAME] = r
    return out
