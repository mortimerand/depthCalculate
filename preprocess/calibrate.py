# -*- coding: utf-8 -*-
"""共享底层量估计：量化步长、σ_slope 噪声底、采样周期。

公式与 legacy 逐字一致（分段位差法.auto_params / 锚点带宽累计法.auto_params）：
  step     = median(round(|Δd| 非零, 3))
  σ_q      = step / √12
  σ_slope(win) = σ_q · √(12/win³) / Δt × 1000   [mm/s]
win 扫描规则同位差法：从 11 起，3σ_slope ≤ 1 mm/s 的最小奇数。
三引擎从元数据读取 quant_step / dt_med，不再各自重复估计。
"""
import numpy as np


def estimate_quant_step(d: np.ndarray) -> float:
    steps = np.abs(np.diff(d.astype(float)))
    steps = steps[steps > 1e-6]
    if len(steps) == 0:
        return 0.0
    return float(np.median(np.round(steps, 3)))


def sigma_slope_mm_s(quant_step: float, dt: float, win: int) -> float:
    sig_q = quant_step / np.sqrt(12.0)
    return sig_q * np.sqrt(12.0 / win ** 3) / dt * 1000.0


def scan_win(quant_step: float, dt: float, thr_mm_s: float = 1.0) -> int:
    """3σ_slope ≤ thr 的最小奇数 win（位差法标定规则）。"""
    win = 11
    while 3 * sigma_slope_mm_s(quant_step, dt, win) > thr_mm_s and win < 201:
        win += 2
    return win


def sampling_stats(tsec: np.ndarray) -> dict:
    dt = np.diff(tsec)
    dt_med = float(np.median(dt))
    n_dup = int((dt == 0).sum())
    fallback = False
    if dt_med <= 0:      # 大量重复时间戳（如毫秒被截断）→ 退化为最小正值中位数
        pos = dt[dt > 0]
        if len(pos):
            dt_med = float(np.median(pos))
            fallback = True
    dt_irr = float((np.percentile(dt, 95) - dt_med) / dt_med) if len(dt) and dt_med > 0 else 0.0
    return {"dt_med": dt_med,
            "fs": (1.0 / dt_med if dt_med > 0 else 0.0),
            "dt_p95_over_median_minus_1": dt_irr,
            "n_duplicate_timestamps": n_dup,
            "dt_median_fallback": fallback}


def calibrate(d_raw: np.ndarray, tsec: np.ndarray) -> dict:
    dt_med = float(np.median(np.diff(tsec))) if len(tsec) > 1 else 0.0
    step = estimate_quant_step(d_raw)
    win = scan_win(step, dt_med) if step > 0 and dt_med > 0 else 11
    return {
        "quant_step": step,
        "quant_step_mm": round(step * 1000, 4),
        "win_auto": win,
        "sigma_slope_win11_mm_s": (round(sigma_slope_mm_s(step, dt_med, 11), 6)
                                   if step > 0 and dt_med > 0 else None),
        "sampling": sampling_stats(tsec),
    }
