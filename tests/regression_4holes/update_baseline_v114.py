# -*- coding: utf-8 -*-
"""v1.14 基线重生成：融合口径（fused）成为生产默认后的基线更新。

有意口径变更（v1.14，见 README 变更说明）：
  - 位差法默认 seg_v_max="fused"：实质差异∧双峰∧锚点背书三条件融合判决，
    14 段判决保留 legacy（每段变化 ≤0.15 m，160-175 为 0.211 m）；
  - _seg_review_fallback（过激回退 5 mm/s）随 fused 退役，JJDQXZK02 两段
    位差法孔深由 21.367/20.983 变为 17.439/18.479（锚点背书口径）；
  - 工况分析输入改为 复审前全量 ∩ v≤5 mm/s（cond_v_ceiling），JJD 指纹
    （分段/孔级可疑 + 嫌疑进尺 6.255/4.377）不变。
锚点法/EDF 结算零变化。

用法：python tests/regression_4holes/update_baseline_v114.py <数据根目录>
写出：基线_4孔23段_v1.14.csv、基线_JJDQXZK02_工况指纹_v1.14.csv（打印 diff）
"""
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from preprocess import run as preprocess_run, read_intermediate
from engines import compute_all
from outputs.flagger import segment_verdict, hole_verdict

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN_HOLES = ["KZK89", "KZK43", "KZK48"]
METHODS = ["分段位差法", "锚点带宽法", "多参数EDF修复版"]


def run_one(path):
    pq = preprocess_run(path, direction_mode="auto", direction_locked="decrease")
    df, meta = read_intermediate(pq)
    os.remove(pq)
    results = compute_all(df, meta)
    return results, meta


def main():
    data_root = os.path.abspath(sys.argv[1])
    old = pd.read_csv(os.path.join(HERE, "基线_4孔23段_v1.12.1.csv"))
    rows, verdict_rows = [], []
    for hole in CLEAN_HOLES:
        hdir = os.path.join(data_root, hole)
        for f in sorted(os.listdir(hdir)):
            if not f.lower().endswith("_data.csv"):
                continue
            m = re.search(r"\((\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)m\)", f)
            if not m:
                continue
            seg_label = f"{float(m.group(1)):g}-{float(m.group(2)):g}m"
            results, meta = run_one(os.path.join(hdir, f))
            row = {"孔号": hole, "孔段": seg_label,
                   "名义孔深(m)": round(meta["segment_b"] - meta["segment_a"], 4)}
            for meth in METHODS:
                row[meth] = (round(results[meth].total, 3)
                             if results[meth].total is not None else None)
            rows.append(row)
            v, _, _ = segment_verdict(results)
            fj = results["分段位差法"].params.get("融合判决", {})
            verdict_rows.append({"孔号": hole, "孔段": seg_label, "工况标识": v,
                                 "fused": fj.get("verdict"), "删除_m": fj.get("删除_m")})
            print(f"{hole} {seg_label}: 位差={row['分段位差法']} 工况={v} fused={fj.get('verdict')}",
                  flush=True)
    new = pd.DataFrame(rows)
    out = os.path.join(HERE, "基线_4孔23段_v1.14.csv")
    new.to_csv(out, index=False, encoding="utf-8-sig")

    print("\n=== 位差法基线 diff（v1.12.1 → v1.14）===")
    mg = old.merge(new, on=["孔号", "孔段"], suffixes=("_旧", "_新"))
    mg["Δ位差法"] = (mg["分段位差法_新"] - mg["分段位差法_旧"]).round(3)
    diff = mg[mg["Δ位差法"].abs() > 0.0005]
    print(diff[["孔号", "孔段", "分段位差法_旧", "分段位差法_新", "Δ位差法"]].to_string(index=False))
    assert (mg["锚点带宽法_新"] - mg["锚点带宽法_旧"]).abs().max() < 0.001
    assert (mg["多参数EDF修复版_新"] - mg["多参数EDF修复版_旧"]).abs().max() < 0.001
    print(f"锚点/EDF 全部恒等 ✓；位差法变更 {len(diff)} 段")

    print("\n=== 干净孔工况标识（应为正常/不可判，不应出现可疑）===")
    vdf = pd.DataFrame(verdict_rows)
    print(vdf.to_string(index=False))
    bad = vdf[vdf["工况标识"] == "可疑"]
    print("干净孔可疑段数:", len(bad))

    # JJD 指纹
    jj_dir = os.path.join(data_root, "JJDQXZK02")
    seg_results = []
    for f in sorted(os.listdir(jj_dir)):
        if f.lower().endswith("_data.csv"):
            results, meta = run_one(os.path.join(jj_dir, f))
            seg_results.append({"file": f, "meta": meta, "results": results})
    hv = hole_verdict(seg_results)
    fp_rows = []
    for seg in seg_results:
        m = seg["meta"]
        seg_label = f"{m['segment_a']:g}-{m['segment_b']:g}m"
        v, ev, _ = segment_verdict(seg["results"])
        row = {"孔段": seg_label, "分段工况标识": v, "孔级工况标识": hv["verdict"]}
        for meth in METHODS:
            row[f"{meth}孔深(m)"] = (round(seg["results"][meth].total, 3)
                                     if seg["results"][meth].total is not None else None)
        for meth, txt in ev.items():
            mm = re.search(r"嫌疑进尺 ([\d.]+) m", txt)
            if mm:
                row[f"{meth}嫌疑进尺(m)"] = float(mm.group(1))
        fp_rows.append(row)
    fp = pd.DataFrame(fp_rows)
    fp_out = os.path.join(HERE, "基线_JJDQXZK02_工况指纹_v1.14.csv")
    fp.to_csv(fp_out, index=False, encoding="utf-8-sig")
    print("\n=== JJD 指纹（v1.14）===")
    print(fp.to_string(index=False))
    print(f"\n写出: {out}\n写出: {fp_out}")


if __name__ == "__main__":
    main()
