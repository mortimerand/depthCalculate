# -*- coding: utf-8 -*-
"""模块四（v1.13）：算法解剖诊断图（只读展示旁路）。

定位：三联图是"结果展示"（算什么），本模块是"决策解剖"（为什么这么算）。
每张图统一三要素：数据 + 决策边界（门限/判据带/噪声底）+ 判决着色，
标题写清本段判决结论；每张图同步导出底层 CSV，供第三方复画核实。

红线：本模块只消费 DrillResult.diag / params["工况分析"]["_diag"]，
不回算、不改写任何结算量；仅在 pipeline 传入 make_diagnostics=True
时启用（引擎经 collect_diag=True 采集中间量）。
"""
from .plots import render_segment_diagnostics

__all__ = ["render_segment_diagnostics"]
