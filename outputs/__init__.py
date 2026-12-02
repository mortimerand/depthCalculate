# -*- coding: utf-8 -*-
"""模块三：输出模块（对照 CSV + 三联图）。展示层：只渲染，不做计算。"""
from .table import build_table
from .plot import plot_segment
from .flagger import segment_verdict, hole_verdict, render_hole_report

__all__ = ["build_table", "plot_segment",
           "segment_verdict", "hole_verdict", "render_hole_report"]
