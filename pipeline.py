# -*- coding: utf-8 -*-
"""文件夹级批量管道：选目录 → 逐段（预处理→三引擎）→ 对照表 + 三联图。

CLI  与 streamlit GUI 共用本模块；GUI 以 progress_cb 回调驱动进度条。
进度回调约定：progress_cb(current:int, total:int, message:str)
"""
import os
import re

import pandas as pd

from preprocess import run as preprocess_run, read_intermediate
from engines import compute_all
from outputs import build_table, plot_segment, hole_verdict, render_hole_report
from diagnostics import render_segment_diagnostics

SEG_PAT = re.compile(r"\((?P<a>\d+(?:\.\d+)?)-(?P<b>\d+(?:\.\d+)?)m\)", re.I)


def collect_segments(folder: str) -> list:
    """收集文件夹内形如 KZKxx(a-bm)_data.csv 的分段文件，按起始深度排序。"""
    files = []
    for f in os.listdir(folder):
        m = SEG_PAT.search(f)
        if f.lower().endswith(".csv") and m:
            files.append((f, float(m.group("a")), float(m.group("b"))))
    files.sort(key=lambda x: x[1])
    return files


def run_folder(folder: str, out_dir: str = None, direction_mode: str = "auto",
               direction_locked: str = "decrease", make_plots: bool = True,
               progress_cb=None, keep_intermediate: bool = False,
               retain_plot_data: bool = False, engine_overrides: dict = None,
               make_diagnostics: bool = False) -> dict:
    """跑一个孔的全部分段。

    retain_plot_data=True 时在返回的 seg["plot_df"] 中仅保留画图所需列
    （t/tsec/Displacement_raw/mask_missing/mask_outlier），供 GUI 做
    窗口放大查看；不保留 Rotation/Pressure/Current，避免整孔常驻内存过大。
    engine_overrides 为 {方法名: {参数名: 值}}，例如
    {"分段位差法": {"seg_v_max": False}} 关闭段平均速度复审（默认 auto 开启）。
    make_diagnostics=True 时引擎采集中间量并在 out_dir/诊断图/ 输出
    三引擎解剖面板 PNG + 底层 CSV（v1.13，纯展示旁路，不影响结算）。
    返回 {"table": DataFrame, "table_path": str|None,
          "segments": [{meta, results, parquet, png, plot_df}], "out_dir": str}
    """
    folder = os.path.abspath(folder)
    files = collect_segments(folder)
    if not files:
        raise FileNotFoundError(f"{folder} 中未找到形如 KZKxx(0-15m)_data.csv 的文件")
    hole_id = files[0][0].split("(")[0]
    out_dir = out_dir or os.path.join(folder, f"{hole_id}_输出")
    os.makedirs(out_dir, exist_ok=True)

    seg_results = []
    n = len(files)
    for i, (f, a, b) in enumerate(files):
        if progress_cb:
            progress_cb(i, n, f"预处理 {f}")
        pq = preprocess_run(os.path.join(folder, f),
                            direction_mode=direction_mode,
                            direction_locked=direction_locked)
        df, meta = read_intermediate(pq)
        if progress_cb:
            progress_cb(i, n, f"三法测算 {f}")
        results = compute_all(df, meta, overrides=engine_overrides,
                              collect_diag=make_diagnostics)
        png = None
        if make_plots:
            png = os.path.join(out_dir, re.sub(r"\.csv$", "_三联图.png", f, flags=re.I))
            plot_segment(df, meta, results, out_png=png)
        diag_pngs = []
        if make_diagnostics:
            if progress_cb:
                progress_cb(i, n, f"解剖诊断图 {f}")
            diag_dir = os.path.join(out_dir, "诊断图")
            base = re.sub(r"\.csv$", "", f, flags=re.I)
            diag_pngs = render_segment_diagnostics(df, meta, results,
                                                   diag_dir, base)
        if not keep_intermediate:
            os.remove(pq)
        plot_df = None
        if retain_plot_data:
            plot_df = (df[["t", "tsec", "Displacement_raw",
                           "mask_missing", "mask_outlier"]]
                       .copy())
        seg_results.append({"file": f, "meta": meta, "results": results,
                            "png": png, "plot_df": plot_df,
                            "diag_files": diag_pngs})
        # 释放整段 df，仅保留轻量 plot_df/results 给 GUI 查看层使用
        del df

    table = build_table(seg_results)
    table_path = os.path.join(out_dir, f"{hole_id}_三方法孔深对照表.csv")
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    # 孔级工况标识（只读旁路）：聚合写盘 + 回传给 GUI 横幅
    hole_v = hole_verdict(seg_results)
    hole_path = os.path.join(out_dir, f"{hole_id}_孔级工况标识.txt")
    with open(hole_path, "w", encoding="utf-8") as fh:
        fh.write(render_hole_report(hole_id, hole_v))
    if progress_cb:
        progress_cb(n, n, f"完成，输出目录 {out_dir}")
    return {"table": table, "table_path": table_path,
            "hole_verdict": hole_v, "hole_verdict_path": hole_path,
            "segments": seg_results, "out_dir": out_dir, "hole_id": hole_id,
            "diag_dir": (os.path.join(out_dir, "诊断图")
                         if make_diagnostics else None)}
