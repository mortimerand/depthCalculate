# -*- coding: utf-8 -*-
"""孔内工况分析仪（v1.12，只读侧信道）。

本层由「过滤器」改为「标识器」：只做工况聚类与测量，输出三档结论 + 证据字典，
不返回任何 keep 数组，不改变任何引擎的结算结果。三引擎（segdiff/anchor/edf）
在各自结算完成后调用本层，把结论挂到 DrillResult.params["工况分析"] 上，
供对照表、孔级聚合与 GUI 展示——纯旁观通道，零结算影响。

机理：扫孔/复钻与真钻进在孔内工况分布上构成分离的两簇；干净孔为单一工况
簇，本层自动得出「正常」。

两种模式（按数据通道自动选择）：
  (P, N) 反相关模式（有 Pressure/Rotation 通道时启用）：
    聚类特征 = 单元（压力中位, 转速中位）。扫孔/复钻 = 带压慢转拖曳
    （钻具在孔内往复，压力升高、转速挂低档），真钻进硬岩 = 高压高转，
    两簇在 (P, N) 空间反相关；若高压簇同时是「更高转」侧，则属硬岩真钻进
    形态（KZK43 各段实证）。
  节奏模式（无多参数通道时退化）：
    聚类特征 = (给进速度, 间隙停顿/段时长)，快往复少簇为嫌疑。

两档结论（分析仪层面）：
  可疑  —— (P,N) 完整签名：严格可分 + 高压少簇 + 带转（n_sus≥30）
           + 压力比≥3×（类别切换）+ 转速反相关（n_sus<0.7×基准）；
           节奏模式：可分 + 更快少簇。
  正常  —— 其余一切状态（单簇/不可分/样本不足/低压少簇/压力比不足/
           转速正相关/保压或基准不转等）。这些「形态冲突」状态经 KZK43/
           KZK89/KZK48 干净孔实证全部为正常工况的聚类结构，不构成异常
           证据，故不作为异常信号上抛；报告原文仍记录具体原因。

第三档「不可判」不在分析仪层面产生，而在聚合层（outputs/flagger.py）：
仅 1 个主法报可疑（孤证不立）时该分段/孔记为不可判。

设计约束（对应《EDF扫孔问题与孔深测算方针》设计原则）：
  - 只用孔内相对特征（中位数/MAD 鲁棒归一化），禁止跨孔绝对阈值；
  - 不消费名义孔深、班报等外部信息；
  - 分窗调用：以每个分段文件为自然窗，窗口内各自聚类；
  - 只标识、不动作：本层输出不进入任何结算路径。

接口：analyze_conditions(v, feat2, feed, n_rot=None, collect_diag=False) -> dict
  v      每单元给进速度 mm/s（节奏模式特征一；(P,N) 模式仅作记录）
  feat2  节奏模式=间隙停顿/段时长；(P,N) 模式=压力中位 MPa
  feed   每单元计入进尺 m（仅用于证据中的嫌疑进尺占比）
  n_rot  每单元转速中位 r/min；非 None 即启用 (P,N) 反相关模式
  collect_diag  诊断旁路（v1.13）：True 时在返回 dict 的 "_diag" 键附带
                聚类明细（单元特征/ok 掩码/簇标签/质心/少簇 id），仅供
                解剖图展示；默认 False，行为与 v1.12 逐字一致
"""
import numpy as np

MIN_UNITS = 12        # 单元数不足不做对比（统计上不可能可靠分出两簇）
MIN_MINOR_FRAC = 0.05  # 少簇占比下限（再小即个别异常段，不构成工况）
_Q_LO, _Q_HI = 0.1, 0.9  # 沿判别方向 10%/90% 分位无重叠 = 严格可分
N_RATIO_MAX = 0.7     # 转速反相关上限：嫌疑转速须 < 0.7×基准（扫孔拖曳签名）
N_SUS_MIN = 30.0      # 嫌疑簇转速下限：扫孔必带转；近零=待机/停顿保压（KZK43 45.8-64.4 实证）
P_RATIO_MIN = 3.0     # 压力分离倍数下限：≥3×=类别切换（扫孔带压/钻进空载）；
                      # 1.x×=工况渐变（KZK89 0-15 实证：干净孔双转速档 P 比 1.14×）

VERDICT_NORMAL = "正常"
VERDICT_SUSPECT = "可疑"
VERDICT_UNKNOWN = "不可判"


def _robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    scale = mad if mad > 1e-12 else (np.std(x) if np.std(x) > 1e-12 else 1.0)
    return (x - med) / scale


def _two_means(X):
    """确定性 2-means：沿两主轴分别用 10%/90% 分位点初始化，取最小 inertia。"""
    best = None
    for axis in range(X.shape[1]):
        order = np.argsort(X[:, axis], kind="stable")
        lo = X[order[max(0, len(order) // 10)]]
        hi = X[order[min(len(order) - 1, 9 * len(order) // 10)]]
        c = np.vstack([lo, hi])
        for _ in range(20):
            d = ((X[:, None, :] - c[None, :, :]) ** 2).sum(-1)
            lab = d.argmin(1)
            new = np.array([X[lab == k].mean(0) if (lab == k).any() else c[k]
                            for k in (0, 1)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((X - c[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab.copy(), c.copy())
    return best[1], best[2]


def analyze_conditions(v, feat2, feed, n_rot=None, collect_diag=False) -> dict:
    """工况分析（只读）。返回证据字典：
    verdict ∈ {正常, 可疑, 不可判}；report 为人类可读一句话；
    mode/minor_frac/p_median/n_median/p_ratio/n_ratio/feed_share 为量化证据
    （不可达时为 None）。本函数无任何副作用。"""
    out = {"verdict": VERDICT_NORMAL, "report": "", "mode": "(节奏)",
           "minor_frac": None, "p_median": None, "n_median": None,
           "p_ratio": None, "n_ratio": None, "feed_share": None,
           "suspect_feed_m": None}
    v = np.asarray(v, float)
    feat2 = np.asarray(feat2, float)
    feed = np.asarray(feed, float)
    pn_mode = n_rot is not None
    if pn_mode:
        n_rot = np.asarray(n_rot, float)
        out["mode"] = "(P,N)"
        ok = np.isfinite(feat2) & np.isfinite(n_rot) & (feat2 >= 0) & (n_rot >= 0)
    else:
        ok = np.isfinite(v) & np.isfinite(feat2) & (v > 0)
    if collect_diag:     # 诊断旁路（v1.13）：单元级明细，供 (P,N)/节奏散点
        out["_diag"] = {"v": v, "feat2": feat2, "feed": feed,
                        "n_rot": (n_rot if pn_mode else None), "ok": ok,
                        "idx": None, "lab": None, "cent": None, "minor_id": None}

    if ok.sum() < MIN_UNITS:
        out["report"] = (f"工况分析{out['mode']}：有效单元 {int(ok.sum())} < {MIN_UNITS}，"
                         f"样本不足未做对比")
        return out

    if pn_mode:
        X = np.column_stack([_robust_z(feat2[ok]), _robust_z(n_rot[ok])])
    else:
        X = np.column_stack([_robust_z(v[ok]), _robust_z(feat2[ok])])
    lab, cent = _two_means(X)
    idx = np.where(ok)[0]
    n0, n1 = int((lab == 0).sum()), int((lab == 1).sum())
    minor_id = 0 if n0 < n1 else 1
    if collect_diag and "_diag" in out:
        out["_diag"].update({"idx": idx, "lab": lab, "cent": cent,
                             "minor_id": minor_id})
    minor_frac = min(n0, n1) / len(lab)
    out["minor_frac"] = round(minor_frac, 3)
    if minor_frac < MIN_MINOR_FRAC:
        out["report"] = (f"工况分析{out['mode']}：单元工况单簇"
                         f"（少簇占比 {minor_frac:.0%} < {MIN_MINOR_FRAC:.0%}），"
                         f"无异常工况证据")
        return out

    # 沿判别方向（两质心连线）投影，要求内 80% 区间不重叠（严格可分）
    w = cent[1 - minor_id] - cent[minor_id]
    nw = np.linalg.norm(w)
    if nw < 1e-9:
        out["report"] = "工况分析：两簇质心重合，不可分，无异常工况证据"
        return out
    w = w / nw
    p = X @ w
    p_min, p_maj = p[lab == minor_id], p[lab == 1 - minor_id]
    if not (np.quantile(p_min, _Q_HI) < np.quantile(p_maj, _Q_LO)):
        out["report"] = (f"工况分析{out['mode']}：两簇沿判别方向内80%区间重叠，"
                         f"可分性不足，无异常工况证据")
        return out

    susp_feed = float(feed[idx[lab == minor_id]].sum())
    tot_feed = float(feed[ok].sum())
    out["feed_share"] = round(susp_feed / tot_feed, 3) if tot_feed > 0 else None
    out["suspect_feed_m"] = round(susp_feed, 3)

    if pn_mode:
        med_p = [float(np.median(feat2[idx[lab == k]])) for k in (0, 1)]
        hi_p_id = int(np.argmax(med_p))
        n_sus = float(np.median(n_rot[idx[lab == minor_id]]))
        n_base = float(np.median(n_rot[idx[lab == 1 - minor_id]]))
        out["p_median"] = (round(med_p[minor_id], 3), round(med_p[1 - minor_id], 3))
        out["n_median"] = (round(n_sus, 1), round(n_base, 1))
        out["n_ratio"] = round(n_sus / max(n_base, 1e-9), 3)
        if n_base >= 1.0:
            out["p_ratio"] = round(med_p[minor_id] / max(med_p[1 - minor_id], 1e-9), 2)

        def _normal_note(reason):
            # 形态冲突状态经干净孔实证均为正常工况结构，不构成异常证据
            out["verdict"] = VERDICT_NORMAL
            out["report"] = (f"工况分析(P,N)：两簇可分（少簇占比 {minor_frac:.0%}），"
                             f"但{reason}，无扫孔/复钻证据")
        if hi_p_id != minor_id:
            _normal_note(f"少簇为低压侧（P 中位 {med_p[minor_id]:.3f} vs "
                         f"{med_p[1-minor_id]:.3f} MPa），属空载/停顿结构")
        elif n_sus < N_SUS_MIN:
            _normal_note(f"高压少簇转速近零（{n_sus:.0f} < {N_SUS_MIN:.0f} r/min），"
                         f"属待机/停顿保压形态，非扫孔（扫孔必带转）")
        elif n_base < 1.0:
            _normal_note(f"基准簇转速近零（{n_base:.0f} r/min），转速对比无意义")
        else:
            p_ratio = med_p[minor_id] / max(med_p[1 - minor_id], 1e-9)
            ratio = n_sus / n_base
            if p_ratio < P_RATIO_MIN:
                _normal_note(f"压力比仅 {p_ratio:.1f}× < {P_RATIO_MIN:.0f}×"
                             f"（属工况渐变/档位微调，非类别切换）")
            elif ratio >= N_RATIO_MAX:
                _normal_note(f"高压少簇转速 {n_sus:.0f} ≥ {N_RATIO_MAX:.0%}×基准 "
                             f"{n_base:.0f} r/min（正相关，属硬岩真钻进形态）")
            else:
                out["verdict"] = VERDICT_SUSPECT
                out["report"] = (
                    f"工况分析(P,N)：可疑——高压少簇（占 {minor_frac:.0%}），"
                    f"P 中位 {med_p[minor_id]:.3f} vs {med_p[1-minor_id]:.3f} MPa"
                    f"（{p_ratio:.0f}×），N {n_sus:.0f} vs {n_base:.0f} r/min"
                    f"（转速比 {ratio:.0%} < {N_RATIO_MAX:.0%} 反相关确认），"
                    f"嫌疑进尺 {susp_feed:.3f} m（占 {out['feed_share']:.0%}），"
                    f"疑扫孔/复钻，建议人工核查（算法不自动剔除）")
    else:
        v_minor = float(np.median(v[idx[lab == minor_id]]))
        v_major = float(np.median(v[idx[lab == 1 - minor_id]]))
        if v_minor <= v_major:
            out["verdict"] = VERDICT_NORMAL
            out["report"] = (f"工况分析(节奏)：两簇可分（少簇占比 {minor_frac:.0%}）"
                             f"但少簇更慢（{v_minor:.2f} ≤ {v_major:.2f} mm/s），"
                             f"无扫孔/复钻证据")
        else:
            out["verdict"] = VERDICT_SUSPECT
            out["report"] = (f"工况分析(节奏)：可疑——更快往复少簇（占 {minor_frac:.0%}，"
                             f"v 中位 {v_minor:.2f} vs {v_major:.2f} mm/s），"
                             f"嫌疑进尺 {susp_feed:.3f} m（占 {out['feed_share']:.0%}），"
                             f"建议人工核查（算法不自动剔除）")
    return out
