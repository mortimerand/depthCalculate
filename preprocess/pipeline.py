# -*- coding: utf-8 -*-
"""预处理管道：raw csv → 标准化中间文件（parquet）。

中间文件内容：
  数据列  t, tsec, Displacement_raw, Displacement_clean, Rotation, Pressure, Current
  标记列  mask_missing, mask_outlier, direction（给进方向符号：decrease=-1）
  元数据  整体 JSON 存入 parquet schema metadata（read_intermediate 还原为 dict）

口径保证：
  - Rotation/Pressure/Current 为原始值（仅电流通道做"选择"，不改数值）；
  - Displacement_clean 暂等于 Displacement_raw（插值策略在各引擎内部，
    平滑默认关闭且只允许以显示辅助列形式存在）；
  - 输入确定则输出确定：清洗日志逐条记录。
"""
import json
import numpy as np
import pandas as pd
import pyarrow as pa

from .io_loader import load_raw, parse_file_identity
from .quality import build_masks, channel_registry, determine_direction
from .calibrate import calibrate

META_KEY = b"drill_meta"


def run(path: str, out_path: str = None,
        direction_mode: str = "auto", direction_locked: str = "decrease",
        extra_meta: dict = None) -> str:
    """执行预处理，写出 parquet 中间文件，返回路径。"""
    df_raw, info = load_raw(path)
    identity = parse_file_identity(path, df_raw)

    d_raw = df_raw["Displacement"].astype(float).values
    t = df_raw["t"]
    # 单位无关的秒数：pandas 2.x 部分版本会按数据精度推断 datetime64[us/ms]，
    # 此时 astype("int64")/1e9 会小 10^3/10^6 倍；total_seconds() 对任何单位正确。
    tsec = (t - t.iloc[0]).dt.total_seconds().values

    cal = calibrate(d_raw, tsec)
    masks = build_masks(df_raw, cal["quant_step"])
    registry, cur_sel = channel_registry(df_raw)
    direc = determine_direction(d_raw, tsec, mode=direction_mode,
                                locked=direction_locked)

    out = pd.DataFrame({
        "t": t.values,
        "tsec": tsec,
        "Displacement_raw": d_raw,
        "Displacement_clean": d_raw.copy(),   # 默认无清洗动作；插值在引擎内
        "Rotation": (df_raw["Rotation"].astype(float).values
                     if "Rotation" in df_raw.columns else np.nan),
        "Pressure": (df_raw["Pressure"].astype(float).values
                     if "Pressure" in df_raw.columns else np.nan),
        "Current": cur_sel["series"].values,
        "mask_missing": masks["mask_missing"].values,
        "mask_outlier": masks["mask_outlier"].values,
    })
    out["direction"] = -1.0 if direc["direction"] == "decrease" else 1.0

    meta = {
        **identity,
        "source_file": path,
        "time_format": info["time_format"],
        "n_rows_raw": info["n_rows_raw"],
        "n_rows_dropped": info["n_rows_dropped"],
        "quant_step": cal["quant_step"],
        "quant_step_mm": cal["quant_step_mm"],
        "win_auto": cal["win_auto"],
        "sigma_slope_win11_mm_s": cal["sigma_slope_win11_mm_s"],
        **cal["sampling"],
        "feed_direction": direc["direction"],
        "direction_mode": direc["mode"],
        "direction_basis": direc["basis"],
        "direction_confidence": direc["confidence"],
        "channels": registry,
        "mask_missing_pct": round(float(masks["mask_missing"].mean()), 6),
        "mask_outlier_count": int(masks["mask_outlier"].sum()),
        "smoothing": None,
        "cleaning_log": info["cleaning_log"],
    }
    if extra_meta:
        meta.update(extra_meta)

    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), META_KEY: json.dumps(meta, ensure_ascii=False).encode("utf-8")})

    if out_path is None:
        import os, re
        base = re.sub(r"\.csv$", "", os.path.basename(path), flags=re.I)
        out_path = os.path.join(os.path.dirname(path), base + ".intermediate.parquet")
    import pyarrow.parquet as pq
    pq.write_table(table, out_path)
    return out_path


def read_intermediate(path: str):
    """读取中间文件，返回 (df, meta)。"""
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    meta = {}
    raw = (table.schema.metadata or {}).get(META_KEY)
    if raw:
        meta = json.loads(raw.decode("utf-8"))
    return table.to_pandas(), meta
