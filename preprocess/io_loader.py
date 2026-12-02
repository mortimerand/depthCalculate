# -*- coding: utf-8 -*-
"""原始 CSV 读取与时间轴统一。

与 legacy 行为对应关系：
  - 完整时间戳解析格式与 批量对照表生成.py prepare_csv / 三脚本 load_data 相同；
  - MM:SS.f 重建（整点回绕 wrap*3600、锚定 2000-01-01）与 legacy 逐字一致；
  - 空行剔除规则与 prepare_csv 一致：仅 MM:SS 路径剔除 Time/Displacement
    任一空白的行；完整时间戳路径不剔（保持现状语义，差异记入清洗日志）。
"""
import re
import pandas as pd

MMSS_PAT = re.compile(r"(?P<m>\d+):(?P<s>\d+\.?\d*)")
SEG_PAT = re.compile(r"\((?P<a>\d+(?:\.\d+)?)-(?P<b>\d+(?:\.\d+)?)m\)", re.I)
FULL_TS_FMT = "%Y-%m-%d %H:%M:%S.%f"


def parse_file_identity(path: str, df: pd.DataFrame) -> dict:
    """从文件名（优先）或 Hole ID 列解析孔号/分段区间/名义孔深。"""
    import os
    name = os.path.basename(path)
    m = SEG_PAT.search(name)
    hole_id, a, b = None, None, None
    if m:
        a, b = float(m.group("a")), float(m.group("b"))
        hole_id = name.split("(")[0]
    elif "Hole ID" in df.columns and df["Hole ID"].notna().any():
        hole_id = str(df["Hole ID"].dropna().iloc[0])
    return {"hole_id": hole_id, "segment_a": a, "segment_b": b,
            "nominal_depth": (round(b - a, 4) if a is not None and b is not None else None)}


def load_raw(path: str):
    """读取原始 CSV，统一时间轴。

    返回 (df, info)：
      df   : 含原始数据列 + "t"(datetime64) 列，按时间排序、索引重置；
      info : dict(time_format, n_rows_raw, n_rows_dropped, cleaning_log)
    """
    df = pd.read_csv(path, encoding="utf-8-sig", na_values=["N/A"], low_memory=False)
    df.columns = df.columns.str.strip()
    log = []

    if "Time" not in df.columns or "Displacement" not in df.columns:
        raise ValueError(f"{path} 缺少 Time/Displacement 列")

    n_raw = len(df)
    s = df["Time"].astype(str)
    t = pd.to_datetime(s, format=FULL_TS_FMT, errors="coerce")

    if t.notna().all() and df["Time"].notna().all():
        time_format = "full"
        df["t"] = t
    else:
        time_format = "mmss"
        n_before = len(df)
        df = df.dropna(subset=["Time", "Displacement"]).reset_index(drop=True)
        n_drop = n_before - len(df)
        if n_drop:
            log.append(f"剔除 Time/Displacement 空白行 {n_drop} 行（MM:SS 路径规则）")
        mm = df["Time"].astype(str).str.extract(MMSS_PAT)
        if mm.isna().any(axis=None):
            raise ValueError(f"{path} 存在无法解析的时间值")
        tsec = mm["m"].astype(float) * 60 + mm["s"].astype(float)
        wrap = (tsec.diff() < -100).cumsum()
        n_wrap = int(wrap.iloc[-1]) if len(wrap) else 0
        if n_wrap > 0:
            log.append(f"时间戳存在 {n_wrap} 次整点回绕，已重建连续时间轴")
        tsec = tsec + wrap * 3600.0
        df["t"] = (pd.Timestamp("2000-01-01")
                   + pd.to_timedelta(tsec - tsec.iloc[0], unit="s"))

    df = df.sort_values("t").reset_index(drop=True)
    log.append(f"时间格式={time_format}，按时间排序后 {len(df)} 行")

    info = {"time_format": time_format, "n_rows_raw": n_raw,
            "n_rows_dropped": n_raw - len(df), "cleaning_log": log}
    return df, info
