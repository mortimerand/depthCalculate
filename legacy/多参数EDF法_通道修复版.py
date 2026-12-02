#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多参数EDF法_通道修复版.py
=========================
在《复现论文版》基础上新增【通道修复模块】（修复点10），其余与论文版一致。

新增模块的依据：KZK43(45.8–64.4m) 参考预处理输出显示，DAPP 对"钻进过程中
转速信号掉零"的时段执行了通道修复——当 压力保持钻进档、位移持续下降 而
转速读数为 0 时，三通道中两通道指向"正在钻进"，反对票（转速=0）在物理上
不可能成立（有钻压且有给进却无转速），按论文3.2节数据漂移段的多通道一致
性思想判为转速传感器失灵，用实际钻进档位值填充转速通道并保留该时段进尺。
（注：论文正文未写明此规则，系由参考输出反推的 DAPP 实际行为。）

判据（同时满足才修复）：
  转速 <= rot_dead(默认0)  且  压力 >= pgear(钻进压力档, 默认1.0MPa)
  且 电流 >= curfloor(默认2A, 排除断电待机)  且 区间位移净下降 >= minfixfeed(默认5mm)
修复方式：该区间转速用全段真实钻进转速中位数填充（缺失插补的通道级实现）。
风险提示：若掉零段实为停转带压滑移（KZK43 该段电流16A vs 真实钻进27A、
速度0.64 vs 0.065 mm/s 提示此可能），本规则会高估孔深约4m——须以班报孔深
独立校核后启用（--no-repair-rot 可关闭，恢复论文严格口径）。

与原版脚本相比的修复点（对照论文逐项核对）：
  1. EDF 判据回到论文定义：n>0 且 P>0（非零值即入循环），循环以转速或压力
     归零为终点，【不合并】相邻循环（论文3.1）。阈值档位仅作可选参数。
  2. 上升段剔除（论文2.2节(1)"上升段……需注意剔除"）：KZK 系列数据中提钻/加杆
     过程转速压力常未归零，EDF 段内须按位移上跳切分为单行程钻进子段，
     提钻区间（进尺<=0 的子段）由边界条件 0<Ls-Le<=Llim 剔除。
  3. 三类异常严格按论文3.2/表1：
     - 过短钻进段：t<t_min 或 进尺<l_min → 删除（论文未给数值，须按钻机标定）；
     - 数据漂移段：段内去趋势后的钻进速度残差 |v|>0.01 mm/min（论文阈值）
       → 视为缺失，交 S3 两点线性插补（论文表1"删除并重新插补"）；
       原版脚本的"转速压力在档则改判机械扰动"规则删除——论文图4/5的标准
       漂移案例恰恰是转速压力保持钻进档，该规则会把论文示例误判为扰动；
     - 尾部平台段：Le<0.5 m 反向遍历删除与末值相同的数据点（论文3.2）。
  4. 可选"速度异常点"处理（--drop-fast，默认关闭）：|v|>v_fast 的快速给进/滑移
     点属非钻进运动（论文2.2节(3)参数离散性/异常速度），剔除后取端点；
     默认关闭以复现参考输出（KZK43 参考数据未启用该剔除）。
  5. 缺失插补统一为两点线性插补（论文3.3验证为最优），NaN 同样处理。
  6. 滤波为巴特沃斯低通（论文3.4验证为最优），零相位 filtfilt，默认关闭
     （参考数据集位移量化噪声小、未启用），--fc 指定截止频率后启用。
  7. 端点取值：首末各 k 点中位数（默认 k=5，约1s，抗 ±1mm 量化噪声；
     论文未明确端点定义，此设置可复现文献参考输出）。
  8. 删除原版"锚点带宽口径B"与"多参数复核改判"（无论文依据且会虚增进尺）。
  9. 电流通道自动选择 Current2（为空时回退 Current1），修复均电流全 NaN 问题。

用法：
  python 多参数EDF法_复现论文版.py 数据.csv [--seg] [--plot] [--fc 0.05]
"""

import argparse
import sys
import numpy as np
import pandas as pd


# ----------------------------------------------------------------数据加载
def load_data(path: str) -> pd.DataFrame:
    """读取并校验原始数据；电流通道 Current2 优先，回退 Current1。"""
    df = pd.read_csv(path, encoding="utf-8-sig", na_values=["N/A"],
                     skipinitialspace=True)
    df.columns = df.columns.str.strip()
    need = {"Time", "Displacement", "Rotation", "Pressure"}
    if not need.issubset(df.columns):
        sys.exit(f"错误：数据需包含 {sorted(need)} 列")
    df["t"] = pd.to_datetime(df["Time"], format="%Y-%m-%d %H:%M:%S.%f")
    df = df.sort_values("t").reset_index(drop=True)
    cur = None
    for cand in ("Current2", "Current1"):
        if cand in df.columns and df[cand].notna().any():
            cur = df[cand].astype(float)
            break
    df["Current"] = cur
    # 转速/压力缺失视为待机档(0)；位移缺失保留为 NaN，交由 S3 插补
    for col in ("Rotation", "Pressure"):
        n = int(df[col].isna().sum())
        if n:
            print(f"[提示] {col} 列 {n} 个缺失值按待机档(0)处理")
            df[col] = df[col].fillna(0.0)
    n = int(df["Displacement"].isna().sum())
    if n:
        print(f"[提示] Displacement 列 {n} 个缺失值交由两点线性插补(S3)")
    return df


# -------------------------S0: 通道修复（转速掉零段，多通道一致性判据）
def repair_rotation_dropout(rot, pre, cur, d, tsec, rot_dead=0.0, p_gear=1.0,
                            cur_floor=2.0, min_feed=0.005, gap_tol=2):
    """钻进中转速信号掉零修复。返回 (修复后rot, 修复段信息[(a,b,进尺m,时长s)])。
    判据：转速<=rot_dead 且 压力>=p_gear 且 电流>=cur_floor 的连续区间，
    位移净下降>=min_feed → 判为转速传感器失灵，用真实钻进转速中位数填充。"""
    n = len(rot)
    if cur is None:
        cur = np.full(n, cur_floor + 1.0)      # 无电流通道时不参与判据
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


# -------------------------------------------------S1: EDF 提取 + 上升段切分
def edf_runs(rot, pre):
    """论文3.1 EDF：active = 转速>0 且 压力>0；以转速或压力归零为终点。
    返回循环边界索引 [(a,b),...]（不合并、不吸收掉档）。"""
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
    """论文2.2(1)：上升段（提钻/加杆，位移上跳）剔除。
    在 EDF 段内按单样本位移上跳切分为单行程钻进子段；提钻区间将表现为
    进尺<=0 的子段，由后续边界条件剔除。up_step 默认 5mm（抗 1mm 量化抖动）。
    提钻抖动产生的 <3 样本碎片直接并入提钻区间丢弃（无钻进意义）。
    返回 (子段列表, 碎片数)。"""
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


# -------------------------------------------------S2b: 数据漂移段（论文3.2）
def drift_mask(seg_d, ts, v_drift_m_s, win_s):
    """段内数据漂移检测：钻进位移具线性规律（论文3.3），先拟合线性趋势，
    对残差按 win_s 窗求速度，|v_res|>阈值(论文0.01 mm/min)判漂移。
    返回与 seg_d 等长的布尔掩码（True=漂移点，视为缺失）。"""
    n = len(seg_d)
    if n < max(20, int(4 * win_s)):
        return np.zeros(n, bool)
    # 钻进位移具线性规律（论文3.3）：段内线性去趋势，对残差求窗口速度
    k1, k0 = np.polyfit(ts, seg_d, 1)
    resid = seg_d - (k1 * ts + k0)
    rs = pd.Series(resid)
    w = max(3, int(win_s / max(np.median(np.diff(ts)), 1e-6)))
    dv = rs.diff(w)
    dtv = pd.Series(ts).diff(w)
    v = (dv / dtv).rolling(w, center=True, min_periods=3).mean()
    # 量化噪声说明：位移分辨率1mm时，任何有限窗的速度噪声本底都远高于
    # 论文的 0.01 mm/min（论文未给出信号处理细节），故阈值取论文值与
    # 段内速度残差 robust 本底(6×MAD)的较大者——干净段不误报，真实漂移
    # （持续单向爬行）仍能被检出。
    vmad = 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    thr = max(v_drift_m_s, 6.0 * vmad)
    out = (v.abs() > thr).fillna(False).values
    # 漂移须有实际位移表现：连续标记区段的位移变化 <10mm 判为量化噪声，撤销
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


# --------------------------------------------S2 附加: 速度异常点（快速给进）
def fast_mask(seg_d, ts, v_fast, win=11, exc_min=0.02):
    """速度异常点：|v|>v_fast 的快速给进/滑移（到位、坠落、点动）属非钻进
    运动（论文2.2(3) 参数离散性）。仅段首连续快速区间且累计位移≥exc_min
    时切除（避免把启动抖动误判为到位），返回 (掩码, 段首切除长度m)。"""
    n = len(seg_d)
    if n < win + 5:
        return np.zeros(n, bool), 0.0
    v = (pd.Series(seg_d).diff(win - 1)
         / pd.Series(np.diff(ts, prepend=ts[0])).rolling(win - 1).sum())
    fast = (v.abs().fillna(0).values > v_fast)
    fast = (pd.Series(fast).rolling(3, center=True).max()
            .fillna(0).values > 0)
    # 段首快速区间：从首个快速样本起做缺口容忍的连续行走（到位发生在段首,
    # 速度窗有滞后, 首个标记通常出现在 win 样本之后, 不能只看前 win//2 个）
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


# -------------------------------------------------S2c: 尾部平台段（论文3.2）
def tail_plateau_mask(seg_d, tsec, plateau_lim=0.5):
    """论文3.2：末尾值小于 0.5 m 时，从末尾反向遍历，删除与末尾第一个值
    相同的数据点（终孔干烧研磨特征）。返回布尔掩码（True=平台点，删除）。"""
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


# -------------------------------------------------------S3: 两点线性插补
def two_point_interp(seg_d, ts):
    """论文3.3：两点线性插补——相邻有效坐标点间直线连接预测缺失段。
    对 NaN/漂移点/平台删除点造成的缺口逐段线性填补（按时间加权）。"""
    s = pd.Series(seg_d, index=ts)
    return s.interpolate(method="index", limit_area="inside").values


# -------------------------------------------------S4: 巴特沃斯滤波（论文3.4）
def butter_filter(seg_d, fs, fc, order=4):
    """零相位巴特沃斯低通（filtfilt，避免相位畸变）。fs 由采样间隔估计。"""
    from scipy.signal import butter, filtfilt
    b, a = butter(order, fc / (fs / 2.0), "low")
    pad = min(3 * (max(len(a), len(b)) - 1), len(seg_d) // 3)
    if pad < 8:
        return seg_d
    return filtfilt(b, a, seg_d, padlen=pad)


# ----------------------------------------------------------------端点进尺
def endpoint_median(seg_d, k, head=True):
    """首端取前 k 点、尾端取后 k 点的中位数（抗 ±1mm 量化噪声，约1s）。"""
    kk = min(k, max(1, len(seg_d) // 3))
    if head:
        return float(np.median(seg_d[:kk]))
    return float(np.median(seg_d[-kk:]))


# ----------------------------------------------------------------绘图
def plot_result(t, d, kept, drop_spans, cum, out_png, title_note=""):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    cls = np.zeros(len(d), dtype=int)          # 0=待机/删除背景
    for a, b in drop_spans:
        cls[a:b + 1] = 2                        # 剔除段
    for a, b in kept:
        cls[a:b + 1] = 1                        # 有效钻进
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(28, 9), dpi=150, sharex=True)
    ax1.plot(t, d, lw=0.3, color="0.8", zorder=1)
    for code, color, label in [(1, "tab:green", "有效钻进段（计入）"),
                               (2, "tab:red", "剔除段（待机/提钻/过短/异常）")]:
        idx = np.where(cls == code)[0]
        first = True
        for grp in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(grp) == 0:
                continue
            ax1.plot(t.iloc[grp], d[grp], lw=1.0, color=color,
                     label=label if first else None, zorder=2)
            first = False
    ax1.set_ylabel("位移 (m)")
    ax1.legend(loc="upper right")
    ax1.set_title(f"位移-时间：EDF 循环划分与计入情况{title_note}")
    ax1.grid(alpha=0.3)
    ax2.plot(t, cum, lw=1.0, color="tab:green")
    ax2.set_ylabel("累计有效进尺 (m)")
    ax2.set_xlabel("时间")
    ax2.set_title(f"累计有效进尺-时间（终值 {cum[-1]:.3f} m）")
    ax2.grid(alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ----------------------------------------------------------------主流程
def main():
    ap = argparse.ArgumentParser(description="复现《水利学报》2024随钻数据预处理论文方法")
    ap.add_argument("csv", help="多参数原始监测数据 CSV 路径")
    ap.add_argument("--seg", action="store_true", help="输出逐循环清单 CSV")
    ap.add_argument("--plot", action="store_true", help="输出计入情况图 PNG")
    ap.add_argument("--out-clean", metavar="CSV", help="输出清洗后标准化数据(含累计进尺列)")
    # S1
    ap.add_argument("--roton", type=float, default=0.0, help="转速入循环阈值, 默认0=论文严格>0")
    ap.add_argument("--pon", type=float, default=0.0, help="压力入循环阈值, 默认0=论文严格>0")
    # S0 通道修复
    ap.add_argument("--no-repair-rot", action="store_true", help="关闭转速掉零通道修复(恢复论文严格口径)")
    ap.add_argument("--pgear", type=float, default=1.0, help="钻进压力档判定阈值(MPa), 默认1.0")
    ap.add_argument("--curfloor", type=float, default=2.0, help="修复判据电流下限(A), 默认2.0")
    ap.add_argument("--minfixfeed", type=float, default=0.005, help="掉零段最小位移下降(m), 默认0.005")
    ap.add_argument("--upstep", type=float, default=0.005, help="段内提钻切分上跳阈值(m), 默认0.005")
    ap.add_argument("--llim", type=float, default=0.6, help="单循环进尺上限=钻杆实际长度(m), 默认0.6")
    ap.add_argument("--nmax", type=float, default=3000.0, help="转速量程上限 r/min")
    ap.add_argument("--pmax", type=float, default=20.0, help="压力量程上限 MPa")
    # S2
    ap.add_argument("--tmin", type=float, default=30.0, help="过短钻进段时间阈值(s), 默认30(按钻机标定)")
    ap.add_argument("--lmin", type=float, default=0.01, help="过短钻进段进尺阈值(m), 默认0.01")
    ap.add_argument("--vdrift", type=float, default=0.01, help="漂移速度阈值(mm/min, 论文3.2), 默认0.01")
    ap.add_argument("--dwin", type=float, default=30.0, help="漂移检测窗(s), 默认30")
    ap.add_argument("--plateau-lim", type=float, default=0.5, help="尾部平台判定位移上限(m), 默认0.5(论文)")
    ap.add_argument("--vfast", type=float, default=5.0, help="速度异常点阈值(mm/s), 默认5")
    ap.add_argument("--drop-fast", action="store_true",
                    help="开启速度异常点(快速给进)剔除(默认关闭: 参考输出未启用)")
    # S4
    ap.add_argument("--fc", type=float, default=None, help="巴特沃斯截止频率(Hz), 给定即启用滤波(论文3.4)")
    ap.add_argument("--order", type=int, default=4, help="滤波器阶数, 默认4")
    # 端点
    ap.add_argument("--endk", type=int, default=5, help="端点中位数取点数, 默认5(约1s)")
    args = ap.parse_args()

    df = load_data(args.csv)
    d = df["Displacement"].values.astype(float)
    rot = df["Rotation"].values.astype(float)
    pre = df["Pressure"].values.astype(float)
    t = df["t"]
    tsec = (t - t.iloc[0]).dt.total_seconds().values  # 单位无关，兼容datetime64[us/ms]
    fs = 1.0 / np.median(np.diff(tsec))
    n = len(df)

    # ============ S1: EDF + 上升段切分 + 边界过滤 ============
    # ============ S0: 转速掉零通道修复（可选，默认开启）============
    repair_log = []
    if not args.no_repair_rot:
        cur_arr = df["Current"].values.astype(float) if df["Current"] is not None else None
        rot, repair_log = repair_rotation_dropout(
            rot, pre, cur_arr, d, tsec, rot_dead=max(args.roton, 0.0),
            p_gear=args.pgear, cur_floor=args.curfloor, min_feed=args.minfixfeed)

    runs = edf_runs(np.where(args.roton > 0, rot - args.roton, rot),
                    np.where(args.pon > 0, pre - args.pon, pre))
    subs, frag = split_tripping(d, runs, args.upstep)

    cand, drop_spans = [], []
    for a, b in subs:
        Ls_raw, Le_raw = d[a], d[b]
        foot_raw = Ls_raw - Le_raw
        dur = tsec[b] - tsec[a]
        if not (0.0 < foot_raw <= args.llim) or \
           rot[a:b + 1].max() > args.nmax or pre[a:b + 1].max() > args.pmax:
            drop_spans.append((a, b))            # 边界过滤: 提钻回退段/量程越界
            continue
        cand.append((a, b))

    kept, seg_rows = [], []
    d_work = d.copy()                            # 清洗后的位移（插补用）
    for k, (a, b) in enumerate(cand):
        dur = tsec[b] - tsec[a]
        foot = d[a] - d[b]
        if dur < args.tmin or foot < args.lmin:
            drop_spans.append((a, b))            # S2a 过短钻进段 → 删除
            seg_rows.append({"段号": k, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                             "时长s": round(dur, 1), "进尺m": round(foot, 4), "类别": "过短钻进段(删除)"})
            continue
        # S2b 数据漂移段 → 视为缺失
        dm = drift_mask(d[a:b + 1], tsec[a:b + 1],
                        args.vdrift / 1000.0 / 60.0, args.dwin)
        # S2 附加 速度异常点(快速给进/滑移) → 删除（可选，默认关闭）
        fm, exc = fast_mask(d[a:b + 1], tsec[a:b + 1], args.vfast / 1000.0) \
                  if args.drop_fast else (np.zeros(b - a + 1, bool), 0.0)
        # S2c 尾部平台段 → 删除（按原始位移判断，论文3.2）
        pm = tail_plateau_mask(d[a:b + 1], tsec[a:b + 1], args.plateau_lim)
        # 掩码汇总: 漂移点→NaN(插补); 快速点/平台点→NaN(插补保留连续性)
        mask = dm | fm | pm
        d_work[a:b + 1][mask] = np.nan
        kept.append((a, b))
        tag = "正常"
        if dm.any(): tag += f"+漂移段({int(dm.sum())}点→两点线性插补)"
        if fm.any(): tag += f"+快速给进(到位{exc*1000:.0f}mm→剔除)"
        if pm.any(): tag += f"+尾部平台({int(pm.sum())}点→剔除)"
        seg_rows.append({"段号": k, "开始": str(t.iloc[a]), "结束": str(t.iloc[b]),
                         "时长s": round(dur, 1), "进尺m": round(foot, 4), "类别": tag})

    # ============ S3: 两点线性插补（仅有效段内部）============
    for a, b in kept:
        s = two_point_interp(d_work[a:b + 1], tsec[a:b + 1])
        s = pd.Series(s).ffill().bfill().values   # 段首/段尾缺口就近填充，保证端点有定义
        d_work[a:b + 1] = s

    # ============ S4: 巴特沃斯滤波（可选, 论文3.4）============
    if args.fc:
        for a, b in kept:
            d_work[a:b + 1] = butter_filter(d_work[a:b + 1], fs, args.fc, args.order)

    # ============ 端点进尺与累计孔深（论文口径 Ls-Le，k点中位数）============
    cum = np.full(n, np.nan)
    acc = 0.0
    for a, b in kept:
        Ls = endpoint_median(d_work[a:b + 1], args.endk, head=True)
        Le = endpoint_median(d_work[a:b + 1], args.endk, head=False)
        acc += Ls - Le
        cum[a:b + 1] = acc
    # 末值前向填充
    for i in range(1, n):
        if np.isnan(cum[i]):
            cum[i] = cum[i - 1] if not np.isnan(cum[i - 1]) else cum[i]

    # ----------------------------------------------------------------输出
    eff = sum(endpoint_median(d_work[a:b + 1], args.endk, True)
              - endpoint_median(d_work[a:b + 1], args.endk, False) for a, b in kept)
    dur_h = (t.iloc[-1] - t.iloc[0]).total_seconds() / 3600
    drill_s = sum(tsec[b] - tsec[a] for a, b in kept)
    total_s = tsec[-1] - tsec[0]

    print("=" * 66)
    print(f"数据文件        : {args.csv}")
    print(f"记录时长        : {dur_h:.2f} h  ({t.iloc[0]} ~ {t.iloc[-1]})  采样约 {fs:.1f} Hz")
    print(f"EDF 判据        : 转速>{args.roton:g} 且 压力>{args.pon:g}"
          f"（论文3.1；段内提钻上跳>{args.upstep*1000:.0f}mm 切分）")
    print("-" * 66)
    if repair_log:
        nfix_row = sum(b - a + 1 for a, b, _, _ in repair_log)
        print(f"[S0] 转速掉零修复: {len(repair_log)} 段 / {nfix_row} 行"
              f"（位移下降合计 {sum(f for _, _, f, _ in repair_log):.3f} m）")
    print(f"EDF 循环        : {len(runs)} 个 → 切分后 {len(subs)} 个子段"
          f"（提钻抖动碎片 {frag} 个并入剔除）")
    print(f"边界过滤剔除    : {len(subs) - len(cand)} 段（提钻回退/进尺越界/量程越界）")
    print(f"过短钻进段剔除  : {len(cand) - len(kept)} 段")
    print(f"有效钻进段      : {len(kept)} 段")
    print(f"[论文口径] 有效进尺 Σ(Ls-Le)  = {eff:.3f} m  （端点首末各{args.endk}点中位数）")
    print("-" * 66)
    print(f"纯钻进时间      : {drill_s/60:.1f} min，占记录时长 {100*drill_s/total_s:.1f}%")
    print(f"平均纯钻速      : {eff/max(drill_s,1e-9)*1000:.2f} mm/s")
    n_drift = sum(1 for r in seg_rows if "漂移段" in r["类别"])
    n_fast = sum(1 for r in seg_rows if "快速给进" in r["类别"])
    n_plat = sum(1 for r in seg_rows if "尾部平台" in r["类别"])
    print(f"异常标注        : 漂移段 {n_drift} 段 / 快速给进 {n_fast} 段 / 尾部平台 {n_plat} 段")
    print("-" * 66)
    print("注1：输出为『累计有效给进量』；复钻取心的重复计深是物理盲区，非孔深本身。")
    print("注2：过短段阈值(tmin/lmin)论文未给数值，须按具体钻机工况标定后使用。")

    if args.seg:
        out = args.csv.rsplit("/", 1)[-1].replace(".csv", "_循环清单.csv")
        pd.DataFrame(seg_rows).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"逐循环清单已保存: {out}")
    if args.out_clean:
        idx = np.concatenate([np.arange(a, b + 1) for a, b in kept]) if kept else np.array([], int)
        oc = pd.DataFrame({
            "No.": df["No."].iloc[idx].values if "No." in df.columns else idx,
            "Time": t.iloc[idx].values,
            "Displacement": d_work[idx],
            "Rotation": rot[idx],
            "Pressure": pre[idx],
        })
        if df["Current"] is not None and df["Current"].notna().any():
            oc["Current"] = df["Current"].iloc[idx].values
        oc["累计进尺"] = cum[idx]
        oc.to_csv(args.out_clean, index=False, encoding="utf-8-sig")
        print(f"清洗后数据已保存: {args.out_clean}（{len(oc)} 行）")
    if args.plot:
        out_png = args.csv.rsplit("/", 1)[-1].replace(".csv", "_复现版计入图.png")
        plot_result(t, d, kept, drop_spans, cum, out_png)
        print(f"计入图已保存: {out_png}")


if __name__ == "__main__":
    main()
