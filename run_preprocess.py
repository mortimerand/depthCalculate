#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预处理 CLI。

用法：
  python run_preprocess.py 数据.csv [--out 中间文件.parquet]
      [--direction auto|decrease|increase]   默认 auto
      [--lock-direction decrease|increase]   direction=locked 时的锁定值

回归期（对齐 KZK89 基线）应使用 --direction locked --lock-direction decrease
（KZK 系列已验证位移减小=给进，基线全程无 --invert）。
"""
import argparse
import json
from preprocess import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--direction", choices=["auto", "locked"], default="auto")
    ap.add_argument("--lock-direction", choices=["decrease", "increase"],
                    default="decrease")
    args = ap.parse_args()

    mode = "locked" if args.direction == "locked" else "auto"
    out = run(args.csv, out_path=args.out, direction_mode=mode,
              direction_locked=args.lock_direction)
    print(f"中间文件已写出: {out}")


if __name__ == "__main__":
    main()
