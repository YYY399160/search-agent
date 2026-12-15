"""
app.py —— 网页版入口：用 Streamlit 把 Agent 包装成网页

运行方式：在命令行里执行
    streamlit run app.py
然后浏览器会自动打开 http://localhost:8501

Streamlit 的原理一句话：整个脚本从上到下重新跑一遍 = 刷新一次页面。
所以每次用户点按钮、点下载，脚本都会从头再执行，这就是为什么下面
要把结果存进 st.session_state（一个"跨刷新的记忆"，不然点下载结果就没了）。
"""

import streamlit as st

from agent import run_agent

# ---------------- 页面基础设置 ----------------
st.set_page_config(page_title="ReAct 智能助手", page_icon="🤖")
st.title("🤖 ReAct 智能助手")
st.caption("输入一个问题，Agent 会自主选择合适的工具来回答。")

# 侧边栏：简单介绍一下三个工具
with st.sidebar:
    st.header("🧰 Agent 的三个工具")
    st.markdown(
        "- **search** —— 联网搜索资料\n"
        "- **read_local_file** —— 读取本地 .txt / .md 文件\n"
        "- **get_weather** —— 查询城市天气\n\n"
        "模型会根据你的问题，自己判断该用哪个。"
    )

# ---------------- 结果的"跨刷新记忆" ----------------
# Streamlit 每次刷新都会重跑脚本，变量全都会清零。
# 存进 st.session_state 的东西不会丢，所以结果要放这里。
if "report" not in st.session_state:
    st.session_state.report = None

# ---------------- 输入区 ----------------
topic = st.text_area(
    "你想问什么？",
    height=90,
    placeholder="举几个例子：\n· 帮我搜集一下人工智能的最新资讯\n· 北京今天天气怎么样\n· report.md 里写了什么内容？",
)

if st.button("🚀 开始运行 Agent", type="primary"):
    if not topic.strip():
        st.warning("请先输入问题！")
    else:
        st.session_state.report = None  # 先清掉上一次的结果，避免新旧混在一起

        # 进度区：Agent 每走一步，on_step 就会往网页上画一行
        try:
            with st.status("Agent 运行中……", expanded=True) as status:

                def on_step(kind, text):
                    """把 Agent 的每一步显示到网页上（run_agent 每走一步调用一次）。"""
                    if kind == "round":
                        st.divider()
                        st.markdown(f"#### 📍 {text}")
                    elif kind == "thought":
                        st.markdown(f"🤔 **模型思考**\n\n{text}")
                    elif kind == "tool":
                        st.markdown(f"🔧 **{text}**")
                    elif kind == "observation":
                        # 工具结果可能很长（比如整个文件的内容），折叠起来点开再看
                        with st.expander("📄 工具结果（点开查看）"):
                            st.text(text)
                    elif kind == "note":
                        st.caption(f"💡 {text}")

                # 真正运行 Agent（on_step 负责把过程实时画到网页上）
                st.session_state.report = run_agent(topic.strip(), on_step=on_step)

            status.update(label="✅ 运行完成", state="complete", expanded=False)
        except Exception as e:
            st.error(f"运行出错了：{e}")

# ---------------- 结果区 ----------------
# 无论是刚跑完，还是点了"下载"导致页面刷新，结果都从这里重新显示。
if st.session_state.report:
    st.divider()
    st.subheader("📋 最终报告")
    st.markdown(st.session_state.report)

    st.download_button(
        "⬇️ 下载报告（.md 文件）",
        data=st.session_state.report,
        file_name="report.md",
        mime="text/markdown",
    )
