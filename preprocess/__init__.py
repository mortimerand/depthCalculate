# -*- coding: utf-8 -*-
"""模块一：数据预处理（统一前置）。

raw csv → 标准化中间文件（parquet：数据列 + 标记列 + 元数据）。

回归约束（与 legacy 三脚本 + 批量对照表生成.py 行为逐位一致的部分）：
  - 时间解析两级逻辑：先试完整时间戳（errors="coerce"），失败回退
    MM:SS.f（含整点回绕）重建连续时间轴，锚定 2000-01-01；
  - MM:SS 路径剔除 Time/Displacement 任一空白的行（与批量层 prepare_csv 一致）；
  - 完整时间戳路径不剔行（与批量层一致）；
  - 按时间排序、reset_index；
  - 多参数通道数值一律不改动，只做存在性/选择登记；
  - 位移列不做任何插值/平滑，缺测只打 mask（插值策略在各引擎内部）。
"""
from .pipeline import run, read_intermediate

__all__ = ["run", "read_intermediate"]
