# -*- coding: utf-8 -*-
"""质量标记与通道登记（只标记、不改数值）。

- mask_missing  : Displacement 缺测标记（插值策略留给各引擎）
- mask_outlier  : 多参数通道极端单点突跳标记（仅标记，引擎可忽略；
                  回归期三引擎均不使用该掩码，保证与基线逐位一致）
- 方向判定     : auto（主趋势，按时长占比给置信度）/ locked（回归期用）
- 通道登记     : 存在性、EDF 电流通道选择（复刻 Current2 优先规则）、全零占位检测
"""
import numpy as np
import pandas as pd


def build_masks(df: pd.DataFrame, quant_step: float) -> pd.DataFrame:
    """生成标记列。位移列只标缺测，不插值、不平滑。"""
    masks = pd.DataFrame(index=df.index)
    masks["mask_missing"] = df["Displacement"].isna().values

    # 极端单点突跳：x[i] 相对左右邻域同向偏离（尖峰/深坑），幅值超阈值。
    # 阈值按各通道物理量程给保守默认值，只抓"明显野点"（如电流 0→140A 单点）。
    outlier = np.zeros(len(df), bool)
    thr_map = {"Current": 50.0, "Rotation": 500.0, "Pressure": 5.0}
    for col, thr in thr_map.items():
        if col not in df.columns or df[col].isna().all():
            continue
        x = df[col].astype(float).values
        d1 = np.abs(np.diff(x, prepend=np.nan))
        d2 = np.abs(np.diff(x, append=np.nan))
        spike = (d1 > thr) & (d2 > thr)
        # 排除缺失边界产生的假突跳
        bad = np.isnan(x) | np.isnan(np.roll(x, 1)) | np.isnan(np.roll(x, -1))
        outlier |= (spike & ~bad)
    masks["mask_outlier"] = outlier
    return masks


def select_current_channel(df: pd.DataFrame) -> dict:
    """复刻 EDF 脚本 load_data 的选择规则：Current2 优先，任一非空即选。"""
    for cand in ("Current2", "Current1"):
        if cand in df.columns and df[cand].notna().any():
            cur = df[cand].astype(float)
            all_zero = bool((cur.dropna() == 0).all())
            return {"source": cand, "series": cur, "all_zero": all_zero}
    return {"source": None, "series": pd.Series(np.nan, index=df.index, dtype=float),
            "all_zero": False}


def channel_registry(df: pd.DataFrame) -> dict:
    """多参数通道存在性登记（数值一律不动）。"""
    cur = select_current_channel(df)
    reg = {
        "rotation_present": bool("Rotation" in df.columns and df["Rotation"].notna().any()),
        "pressure_present": bool("Pressure" in df.columns and df["Pressure"].notna().any()),
        "current_source": cur["source"],
        "current_all_zero": bool(cur["all_zero"]),
        "displacement2_present": bool("Displacement2" in df.columns
                                      and df["Displacement2"].notna().any()),
    }
    return reg, cur


def determine_direction(d: np.ndarray, tsec: np.ndarray, mode: str = "auto",
                        locked: str = "decrease",
                        v_slow: float = 0.02) -> dict:
    """给进方向判定。

    mode="locked"（回归期）：直接使用锁定值，依据写入元数据；
    mode="auto"：慢速运动量法——钻进是慢速给进（v<20mm/s），提钻/复位是
                 快速跳跃；对 |v|<v_slow 的位移变化分别累计上行/下行量，
                 量大者为给进方向。置信度=主导方占比。
                 注：KZK89(0-15m) 验证——首末中位数法在此类"末值复位"
                 段必然误判（首0.114<末0.491→increase，实为decrease），
                 慢速法 down=19.5m vs up=3.2m，判定正确。
    返回 direction ∈ {"decrease","increase"}（位移减小/增大为给进）。
    """
    if mode == "locked":
        return {"direction": locked, "mode": "locked",
                "basis": f"锁定值（{locked}=给进），用于回归期对齐基线",
                "confidence": None}

    dd = np.diff(d.astype(float))
    dt = np.diff(tsec)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.abs(dd) / np.where(dt > 0, dt, np.nan)
    slow = (v < v_slow) & ~np.isnan(v)
    down = float(-dd[(dd < 0) & slow].sum())
    up = float(dd[(dd > 0) & slow].sum())
    if down + up < 1e-6:
        direction, conf = "decrease", 0.0
    else:
        direction = "decrease" if down >= up else "increase"
        conf = max(down, up) / (down + up)
    return {"direction": direction, "mode": "auto",
            "basis": f"慢速(v<{v_slow*1000:.0f}mm/s)下行={down:.2f}m vs 上行={up:.2f}m",
            "confidence": round(conf, 4)}
