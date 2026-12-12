# -*- coding: utf-8 -*-
"""随钻数据处理工具 GUI（第一层：选目录 → 运行 → 表格 + 图）。

启动（项目根目录）：
  streamlit run gui/streamlit_app.py

说明：
  - 后台线程执行批量管道，主线程轮询进度，不阻塞页面刷新；
  - 结果仅存会话内（页面刷新需重跑）；对照表与图已落盘到输出目录。
"""
import os
import queue
import threading

import pandas as pd
import streamlit as st

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import run_folder  # noqa: E402
from outputs import plot_segment  # noqa: E402

st.set_page_config(page_title="随钻数据处理工具", layout="wide")
st.title("随钻数据处理工具 · 三方法孔深对照")
st.caption("分段位差法 / 锚点带宽累计法 / 多参数EDF法（通道修复版）")

with st.sidebar:
    st.header("运行设置")
    folder = st.text_input("数据文件夹", value="",
                           placeholder="存放 KZKxx(a-bm)_data.csv 的目录")
    direction = st.selectbox("给进方向",
                             ["locked: 位移减小=给进", "locked: 位移增大=给进",
                              "auto（自动判定，慢速运动量法）"],
                             help="默认 locked+位移减小（KZK 系列验证口径）。"
                                  "auto 用慢速运动量法判定并给出置信度，置信度<0.7 时建议人工确认。")
    make_plots = st.checkbox("生成三联图（每段一张）", value=True)
    make_diag = st.checkbox("生成算法解剖诊断图（每引擎面板+底层CSV）", value=False,
                            help="v1.13：位差法段速分布/滑窗速度判据带、锚点轨迹与事件分类、"
                                 "EDF 循环段判决与 (P,N) 工况聚类散点，输出到 输出目录/诊断图/。"
                                 "纯展示旁路，不影响结算；用于算法探讨与误差溯源。")
    keep_inter = st.checkbox("保留中间文件(parquet)", value=False)
    seg_review = st.selectbox("位差法·段平均速度复审",
                              ["fused 融合（默认）", "auto 自动", "固定 5 mm/s",
                               "固定 10 mm/s", "关闭（legacy 口径）"],
                              help="v1.14 默认 fused 融合：复审删除当且仅当「差异实质∧速度分布双峰∧"
                                   "锚点法背书」三条件成立，否则保留 legacy 口径——单口径输出，"
                                   "判决证据记 params/诊断图。auto 模式按双峰谷门限直接复审，并并列输出"
                                   " legacy 对照口径；固定值或关闭则按手动口径。")
    st.caption("工况标识：算法只标识、不剔除扫孔/复钻（只读旁路，见结果页孔级横幅"
               "与「孔级工况标识.txt」）。")
    run_btn = st.button("运行", type="primary", disabled=not folder)

if "job" not in st.session_state:
    st.session_state.job = None  # {q, thread, folder}
if "pages" not in st.session_state:
    st.session_state.pages = []  # [{id, title, result}]，每次运行一个子页面，可并存
if "page_seq" not in st.session_state:
    st.session_state.page_seq = 0


def worker(q, folder, mode, locked, plots, keep, engine_overrides, diag=False):
    def cb(cur, tot, msg):
        q.put(("progress", cur, tot, msg))
    try:
        res = run_folder(folder, direction_mode=mode, direction_locked=locked,
                         make_plots=plots, keep_intermediate=keep, progress_cb=cb,
                         retain_plot_data=plots, engine_overrides=engine_overrides,
                         make_diagnostics=diag)
        q.put(("done", res))
    except Exception as e:
        q.put(("error", f"{type(e).__name__}: {e}"))


if run_btn:
    mode = "locked" if direction.startswith("locked") else "auto"
    locked = "decrease" if "减小" in direction else "increase"
    seg_v_max = {"fused 融合（默认）": "fused", "auto 自动": "auto",
                 "固定 5 mm/s": 5.0, "固定 10 mm/s": 10.0,
                 "关闭（legacy 口径）": False}[seg_review]
    engine_overrides = {"分段位差法": {"seg_v_max": seg_v_max}}
    q = queue.Queue()
    th = threading.Thread(target=worker, args=(q, folder, mode, locked, make_plots,
                                               keep_inter, engine_overrides, make_diag),
                          daemon=True)
    st.session_state.job = {"q": q, "thread": th, "folder": folder}
    th.start()

job = st.session_state.job
if job:
    bar = st.progress(0.0, text="准备中…")
    status = st.empty()
    while True:
        try:
            msg = job["q"].get(timeout=0.2)
        except queue.Empty:
            if not job["thread"].is_alive() and job["q"].empty():
                break
            continue
        kind = msg[0]
        if kind == "progress":
            _, cur, tot, text = msg
            bar.progress(min(cur / max(tot, 1), 1.0), text=f"({cur}/{tot}) {text}")
            status.write(text)
        elif kind == "done":
            res = msg[1]
            st.session_state.page_seq += 1
            base = os.path.basename(job["folder"].rstrip("/\\")) or job["folder"]
            title = f"{base} · {res['hole_id']} · 运行{st.session_state.page_seq}"
            st.session_state.pages.append({"id": st.session_state.page_seq,
                                           "title": title, "result": res})
            bar.progress(1.0, text="完成")
            break
        elif kind == "error":
            st.error(f"运行失败：{msg[1]}")
            st.session_state.job = None
            st.stop()
    st.session_state.job = None

def render_result(res, prefix):
    """渲染一次运行的完整结果（对照表 + 分段详情 + 窗口放大）。prefix 保证各页控件键隔离。"""
    st.success(f"完成：{res['hole_id']}，输出目录 {res['out_dir']}")
    # 孔级工况标识横幅（只读旁路：可疑=≥2法交叉印证，不可判=孤证/形态冲突）
    hv = res.get("hole_verdict")
    if hv:
        if hv["verdict"] == "可疑":
            st.error(f"⚠️ 孔级工况标识：可疑（{'、'.join(hv['suspect_methods'])} 交叉印证"
                     f"扫孔/复钻签名）——结算值为下限，请人工核查\n\n{hv['summary']}")
        elif hv["verdict"] == "不可判":
            st.warning(f"❔ 孔级工况标识：不可判（有异常信号但无法定性）"
                       f"——请人工核查\n\n{hv['summary']}")
        else:
            st.success("✅ 孔级工况标识：正常（无异常工况证据）")
        st.caption(f"孔级标识已保存：{res.get('hole_verdict_path')}")
    table = res["table"]
    # 标色：离散度(%最深到达) ≥10% 标红（人工复核），3~10% 标黄（抽检）
    def highlight(row):
        if row.get("离散度标红") is True or row.get("离散度标红") == "True":
            return ["background-color: #ffd6d6"] * len(row)
        if row.get("离散度标黄") is True or row.get("离散度标黄") == "True":
            return ["background-color: #fff3c4"] * len(row)
        return [""] * len(row)
    drop_cols = [c for c in ("离散度标红", "离散度标黄") if c in table.columns]
    show = table.drop(columns=drop_cols) if drop_cols else table
    st.subheader("三方法孔深对照表")
    st.dataframe(show.style.apply(highlight, axis=1), width="stretch")
    st.caption(f"对照表已保存：{res['table_path']}（Excel 可直接打开；标红=分歧≥10%最深到达，"
               "标黄=3~10%，阈值为保守暂定值待班报定标）")
    if res.get("diag_dir"):
        st.caption(f"算法解剖诊断图已保存：{res['diag_dir']}"
                   "（每引擎一张解剖面板 + 底层 CSV，供算法探讨复画）")

    st.subheader("分段详情")
    for seg in res["segments"]:
        m0 = seg["meta"]
        if m0.get("direction_mode") == "auto":
            conf = m0.get("direction_confidence")
            icon = "✅" if (conf or 0) >= 0.7 else "⚠️"
            st.caption(f"{icon} 方向自动判定: {m0.get('feed_direction')}="
                       f"给进，置信度 {conf}（{m0.get('direction_basis')}）")
        label = seg["file"]
        with st.expander(f"{label} — 三法: " + ", ".join(
                f"{m} {('%.3f' % r.total) if r.total is not None else '不适用'}"
                for m, r in seg["results"].items())):
            warns = [f"**{m}**" for m, r in seg["results"].items() if r.warnings]
            for m, r in seg["results"].items():
                if r.total is None and r.notes:
                    # total=None 时 notes 带真实原因（缺通道/异常堆栈），必须展示
                    st.error(f"{m} 无结果：{r.notes}")
                for w in r.warnings:
                    st.warning(f"{m}: {w}")
            if seg.get("png") and os.path.exists(seg["png"]):
                st.image(seg["png"], width="stretch")
            else:
                st.info("未生成图（可在设置中勾选生成三联图后重跑）")

            pdf = seg.get("plot_df")
            if pdf is not None and len(pdf) > 0:
                tsec = pdf["tsec"].astype(float)
                t0 = float(tsec.iloc[0])
                t1 = float(tsec.iloc[-1])
                st.caption("窗口放大查看：仅显示已算出的计入掩码，不重新跑算法；累计曲线仍为全局口径。")
                win_mode = st.selectbox("窗口方式", ["整段", "按起止分钟", "中心±分钟"],
                                        index=0, key=f"{prefix}|win_mode|{label}")
                start_min, end_min = t0 / 60.0, t1 / 60.0
                if win_mode == "按起止分钟":
                    c1, c2 = st.columns(2)
                    start_min = c1.number_input("开始(min，相对段首)", min_value=t0 / 60.0,
                                                max_value=t1 / 60.0, value=t0 / 60.0,
                                                step=0.1, key=f"{prefix}|win_start|{label}")
                    end_min = c2.number_input("结束(min，相对段首)", min_value=t0 / 60.0,
                                              max_value=t1 / 60.0, value=t1 / 60.0,
                                              step=0.1, key=f"{prefix}|win_end|{label}")
                elif win_mode == "中心±分钟":
                    dur_min = (t1 - t0) / 60.0
                    default_half = min(5.0, max(0.1, dur_min / 2.0))
                    c1, c2 = st.columns(2)
                    center_min = c1.number_input("中心(min，相对段首)", min_value=t0 / 60.0,
                                                 max_value=t1 / 60.0, value=(t0 / 60.0 + t1 / 60.0) / 2.0,
                                                 step=0.1, key=f"{prefix}|win_center|{label}")
                    half_min = c2.number_input("半窗宽(min)", min_value=0.1,
                                               max_value=max(0.1, dur_min / 2.0),
                                               value=default_half, step=0.1,
                                               key=f"{prefix}|win_half|{label}")
                    start_min = max(t0 / 60.0, center_min - half_min)
                    end_min = min(t1 / 60.0, center_min + half_min)
                if st.button("生成窗口三联图", key=f"{prefix}|win_plot|{label}"):
                    if end_min <= start_min:
                        st.error("窗口结束必须大于开始。")
                    else:
                        try:
                            fig, _ = plot_segment(pdf, seg["meta"], seg["results"],
                                                  x_window=(start_min * 60.0, end_min * 60.0))
                            st.pyplot(fig)
                            import matplotlib.pyplot as plt
                            plt.close(fig)
                        except Exception as e:
                            st.error(f"窗口图生成失败：{type(e).__name__}: {e}")


# ---------------- 多子页面：每次运行一页，可并存对比 ----------------
pages = st.session_state.pages
if pages:
    st.subheader("运行结果页（每页保留一次运行，一孔一页，可并存切换查看）")
    if st.button("清空全部结果页", disabled=not pages):
        st.session_state.pages = []
        st.rerun()
    tabs = st.tabs([p["title"] for p in pages])
    for tab, p in zip(tabs, pages):
        with tab:
            head_l, head_r = st.columns([6, 1])
            with head_r:
                if st.button("关闭本页", key=f"close|{p['id']}"):
                    st.session_state.pages = [x for x in st.session_state.pages
                                              if x["id"] != p["id"]]
                    st.rerun()
            render_result(p["result"], prefix=f"p{p['id']}")
elif not job:
    st.info("在左侧选择数据文件夹后点击「运行」。文件名需形如 KZKxx(0-15m)_data.csv。"
            "每次运行生成一个结果子页面，可多次运行并存对比不同孔。")
