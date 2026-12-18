import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from preprocess import run as preprocess_run, read_intermediate
from engines import anchor


# ==================== 1. 手动设置 ====================

csv_path = r"D:\temp\天工杯\ppt软件\UBZK01\UBZK01(0-18.2m)_data.csv"

out_dir = Path(r"D:\temp\天工杯\ppt软件\输出")
out_dir.mkdir(parents=True, exist_ok=True)

# 这里手动指定图例中的算法名称
# 只影响显示，不修改程序内部的方法名
legend_name = ""

# 如果位移减小代表给进，使用 decrease
# 如果位移增大代表给进，改为 increase
direction_locked = "decrease"


# ==================== 2. 预处理CSV ====================

pq_path = preprocess_run(
    csv_path,
    direction_mode="locked",
    direction_locked=direction_locked
)

try:
    df, meta = read_intermediate(pq_path)

    # ==================== 3. 只调用锚点法 ====================

    result = anchor.compute(df, meta)

    print("有效给进总量（m）：", result.total)
    print("计入标记的样本数：", int(result.mask_included.sum()))
    print("健康度指标：", result.health["metrics"])
    print("告警：", result.health["warnings"])


    # ==================== 4. 准备绘图数据 ====================

    # 重置索引，保证时间、位移和掩码按相同行号对应
    t = df["t"].reset_index(drop=True)

    # 注意：这里使用原始位移绘图，不使用内部插值或方向取反后的数据
    d = df["Displacement_raw"].to_numpy(dtype=float)

    # True 表示该样本位于锚点法计入有效位移的显示区域
    mask = np.asarray(result.mask_included, dtype=bool)

    if len(mask) != len(df):
        raise ValueError("mask_included 长度与CSV数据行数不一致")


    # ==================== 5. 绘制原始位移折线图 ====================

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(16, 6), dpi=130)

    # 第一层：全部原始位移，使用浅灰色
    ax.plot(
        t,
        d,
        color="0.75",
        linewidth=0.7,
        label="原始位移",
        zorder=1
    )

    # 第二层：只高亮被计入的原始位移best
    # 不连续的计入区域分别绘制，避免跨过未计入区域连线best
    included_idx = np.flatnonzero(mask)

    groups = np.split(
        included_idx,
        np.flatnonzero(np.diff(included_idx) > 1) + 1
    )

    first_group = True

    for grp in groups:
        if len(grp) == 0:
            continue

        ax.plot(
            t.iloc[grp],
            d[grp],
            color="tab:orange",
            linewidth=1.5,
            marker=".",
            markersize=2.5,
            # 只给第一段添加图例，避免图例重复
            label=f"{legend_name}计入有效位移" if first_group else None,
            zorder=2
        )

        first_group = False

    if not mask.any():
        print("提示：本次计算没有任何样本被标记为计入有效位移。")

    ax.set_title(
        f"原始位移:18.2m｜有效给进 {result.total:.3f} m",
        fontsize=15
    )
    ax.set_xlabel("时间")
    ax.set_ylabel("原始位移（m）")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    
    # —— 新增：隐藏横轴的具体刻度（时间数字标签），保留轴线、刻度短线与网格 ——
    # 若想连刻度短线也去掉，改用：ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    # 若想整条横轴完全隐藏，改用：ax.get_xaxis().set_visible(False)
    ax.set_xticks([])

    # autofmt_xdate 只负责旋转/对齐标签，标签已隐藏后无实际作用，保留即可
    fig.autofmt_xdate()
    fig.tight_layout()

    png_path = out_dir / "锚点法_原始位移计入情况.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")

    # 在本地运行时显示图片
    plt.show()
    plt.close(fig)


    # ==================== 6. 输出计算清单 ====================

    # 分段结果
    result.segments.to_csv(
        out_dir / "锚点法_分段清单.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 每一行原始数据的计入情况
    detail_df = pd.DataFrame({
        "Time": t,
        "原始位移m": d,
        "是否计入有效位移": mask,
        "累计有效给进m": np.asarray(result.cumulative, dtype=float)
    })

    detail_df.to_csv(
        out_dir / "锚点法_逐样本计入明细.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("图片已保存：", png_path)
    print("结果目录：", out_dir)

finally:
    # 删除预处理生成的临时中间文件
    if os.path.exists(pq_path):
        os.remove(pq_path)