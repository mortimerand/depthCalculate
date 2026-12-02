#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量对照表生成.py
==================
对一个钻孔的全部分段 CSV 数据，自动运行三种有效钻进测算方法
（分段位差法 / 锚点带宽累计法 / 多参数EDF法_通道修复版），
生成"孔段 - 三方法算得值 - 与名义孔深误差"对照表 CSV。

用法
----
  python 批量对照表生成.py 数据文件夹 [--out 输出.csv]

数据文件夹要求
--------------
  文件名形如  KZK89(0-15m)_data.csv、KZK89(15-37m)_data.csv …
  名义孔深自动从文件名中的深度区间解析（0-15 → 15 m）。

  兼容两种时间格式：
    ① 2026-3-12 8:17:18.308  完整时间戳（绝大多数分段）；
    ② 57:36.8  MM:SS.f（可能跨整点回绕）——自动重建连续时间轴；
  兼容文件尾部大面积空行（自动剔除）。

  若某孔给进方向为"位移增大"（安装方向与 KZK 系列相反），
  运行时应加 --invert 统一取反。

输出
----
  CSV 列: 孔段(m), 名义孔深(m),
          分段位差法(m)/(误差m)/(误差%), 锚点带宽法..., 多参数EDF修复版...,
          全段合计行, (0至末段前小计行, 供剔除异常段后评估精度)

依赖
----
  三种方法脚本需与本脚本位于同一目录（或 --scripts 指定目录）：
    分段位差法.py / 锚点带宽累计法.py / 多参数EDF法_通道修复版.py
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

SEG_PAT = re.compile(r"\((?P<a>\d+(?:\.\d+)?)-(?P<b>\d+(?:\.\d+)?)m\)", re.I)


# ---------------------------------------------------------------- 数据清洗
def prepare_csv(src: str, tmpdir: str) -> str:
    """统一时间格式、剔除空行。已符合标准格式的文件原样返回路径。"""
    df = pd.read_csv(src, encoding="utf-8-sig", na_values=["N/A"], low_memory=False)
    df.columns = df.columns.str.strip()
    if "Time" not in df.columns or "Displacement" not in df.columns:
        sys.exit(f"错误：{src} 缺少 Time/Displacement 列")
    s = df["Time"].astype(str)
    t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    ok = t.notna().all() and df["Time"].notna().all()
    if ok:
        return src                                        # 标准时间戳且无缺失，直接用
    # 剔除空行 + MM:SS 时间轴重建
    df = df.dropna(subset=["Time", "Displacement"]).reset_index(drop=True)
    mm = df["Time"].astype(str).str.extract(r"(?P<m>\d+):(?P<s>\d+\.?\d*)")
    if mm.isna().any(axis=None):
        sys.exit(f"错误：{src} 存在无法解析的时间值")
    ts = mm["m"].astype(float) * 60 + mm["s"].astype(float)
    wrap = (ts.diff() < -100).cumsum()                    # 整点回绕
    ts = ts + wrap * 3600.0
    tser = pd.Timestamp("2000-01-01") + pd.to_timedelta(ts - ts.iloc[0], unit="s")
    df["Time"] = tser.dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    out = os.path.join(tmpdir, os.path.basename(src))
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[清洗] {os.path.basename(src)}: 空行/MM:SS时间轴已处理 ({len(df)} 行)")
    return out


# ---------------------------------------------------------------- 方法运行
def parse_val(script: str, out: str):
    if script.startswith("分段位差法"):
        m = re.search(r"有效钻进给进量\(大段净值累加\):\s*([\d.]+)\s*m", out)
    elif script.startswith("锚点带宽"):
        m = re.search(r"有效钻进给进量\s*:\s*([\d.]+)\s*m\s*← 主输出", out)
    else:
        m = re.search(r"有效进尺 Σ\(Ls-Le\)\s*=\s*([\d.]+)\s*m", out)
    return float(m.group(1)) if m else None


def run_method(script_path: str, csv: str, invert: bool):
    cmd = [sys.executable, script_path, csv]
    if invert:
        cmd.append("--invert")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    return parse_val(os.path.basename(script_path), r.stdout + r.stderr)


METHODS = [("分段位差法.py", "分段位差法"),
           ("锚点带宽累计法.py", "锚点带宽法"),
           ("多参数EDF法_通道修复版.py", "多参数EDF修复版")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="存放该孔全部分段 CSV 的文件夹")
    ap.add_argument("--out", default=None, help="输出 CSV 路径（默认 文件夹/孔号_三方法孔深对照表.csv）")
    ap.add_argument("--scripts", default=None, help="三种方法脚本所在目录（默认本脚本同目录）")
    ap.add_argument("--invert", action="store_true",
                    help="全部段统一取反位移方向（仅当确认给进方向为位移增大时使用；"
                         "默认不取反。KZK 系列已验证为位移减小=给进）")
    args = ap.parse_args()

    sdir = args.scripts or os.path.dirname(os.path.abspath(__file__))
    for s, _ in METHODS:
        if not os.path.exists(os.path.join(sdir, s)):
            sys.exit(f"错误：找不到方法脚本 {s}（用 --scripts 指定目录）")

    # ---- 收集分段文件并按起始深度数值排序（名义孔深从文件名解析）----
    files = []
    for f in os.listdir(args.folder):
        m = SEG_PAT.search(f)
        if f.lower().endswith(".csv") and m:
            files.append((f, float(m.group("a")), float(m.group("b"))))
    files.sort(key=lambda x: x[1])                       # 按孔深数值排序，非字符串序
    if not files:
        sys.exit(f"错误：{args.folder} 中未找到形如 KZKxx(0-15m)_data.csv 的文件")
    hole_id = files[0][0].split("(")[0]

    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for f, a, b in files:
            nom = round(b - a, 4)
            csv = prepare_csv(os.path.join(args.folder, f), tmpdir)
            row = {"孔段(m)": f"{a:g}-{b:g}", "名义孔深(m)": nom}
            for s, key in METHODS:
                v = run_method(os.path.join(sdir, s), csv, args.invert)
                if v is None:
                    print(f"[警告] {key} 在 {f} 上运行失败")
                row[f"{key}(m)"] = round(v, 3) if v is not None else None
                row[f"{key}误差(m)"] = round(v - nom, 3) if v is not None else None
                row[f"{key}误差(%)"] = round(100 * (v - nom) / nom, 1) if v is not None else None
            rows.append(row)

    # ---- 合计与小计 ----
    tot_nom = round(sum(r["名义孔深(m)"] for r in rows), 4)
    tot = {"孔段(m)": "全段合计", "名义孔深(m)": tot_nom}
    sub_nom = round(sum(r["名义孔深(m)"] for r in rows[:-1]), 4)   # 剔除末段小计
    sub = {"孔段(m)": "前段小计(剔除末段)", "名义孔深(m)": sub_nom}
    for _, key in METHODS:
        t_ = sum(r[f"{key}(m)"] for r in rows if r[f"{key}(m)"] is not None)
        tot[f"{key}(m)"] = round(t_, 3)
        tot[f"{key}误差(m)"] = round(t_ - tot_nom, 3)
        tot[f"{key}误差(%)"] = round(100 * (t_ - tot_nom) / tot_nom, 1)
        s_ = sum(r[f"{key}(m)"] for r in rows[:-1] if r[f"{key}(m)"] is not None)
        sub[f"{key}(m)"] = round(s_, 3)
        sub[f"{key}误差(m)"] = round(s_ - sub_nom, 3)
        sub[f"{key}误差(%)"] = round(100 * (s_ - sub_nom) / sub_nom, 1)
    rows += [tot, sub]

    out = args.out or os.path.join(args.folder, f"{hole_id}_三方法孔深对照表.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n对照表已保存: {out}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
