# -*- coding: utf-8 -*-
"""统一数据结构。

DrillResult:
  total         有效给进总量 (m)；方法不适用/失败时为 None
  segments      段级清单 DataFrame（列由各引擎定义，与 legacy 清单一致）
  mask_included 逐样本计入掩码（True=计入有效给进），与 df 等长
  cumulative    逐样本累计给进曲线（可空；展示层用）
  health        {"metrics": dict, "warnings": [str]}
  params        生效参数（自动标定或覆写），供 GUI 展示与追溯
  notes         方法适用性说明（如 EDF 缺通道时的原因）
  diag          算法解剖诊断数据（v1.13，可空）：绘图就绪的中间量
                （速度序列/标定直方图/逐段速度/事件清单/聚类明细），
                仅供 diagnostics/ 解剖图与 CSV 导出使用，纯展示旁路，
                仅在 collect_diag=True 时采集，不参与、不影响任何结算。
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


class EngineNotApplicable(Exception):
    """方法不适用（如 EDF 缺多参数通道）——由引擎抛出，registry 转为
    total=None 的结构化结果，不视为运行错误。"""


@dataclass
class DrillResult:
    method: str
    total: Optional[float] = None
    segments: Optional[pd.DataFrame] = None
    mask_included: Optional[np.ndarray] = None
    cumulative: Optional[np.ndarray] = None
    health: dict = field(default_factory=lambda: {"metrics": {}, "warnings": []})
    params: dict = field(default_factory=dict)
    notes: str = ""
    diag: dict = field(default_factory=dict)

    @property
    def warnings(self):
        return self.health["warnings"]

    def add_warning(self, w: str):
        self.health["warnings"].append(w)
