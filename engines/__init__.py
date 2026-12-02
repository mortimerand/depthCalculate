# -*- coding: utf-8 -*-
"""模块二：三算法引擎（统一接口，去 I/O 耦合）。

每个引擎: compute(df, meta, **overrides) -> DrillResult
  - df   : 预处理中间文件的数据列 + 标记列
  - meta : 元数据（方向、量化步长、名义孔深等）
  - 算法内禁止 print/plt；展示层决定渲染方式
"""
from .base import DrillResult, EngineNotApplicable
from . import segdiff, anchor, edf
from .registry import ENGINES, compute_all

__all__ = ["DrillResult", "EngineNotApplicable", "ENGINES", "compute_all",
           "segdiff", "anchor", "edf"]
