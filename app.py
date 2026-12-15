"""
app.py —— 网页版入口（聊天式）：用 Streamlit 把 Agent 包装成聊天机器人

运行方式：在命令行里执行
    streamlit run app.py
然后浏览器会自动打开 http://localhost:8501

聊天界面的工作方式（Streamlit 的规矩：每次交互 = 整个脚本从头重跑一遍）：
    1. st.session_state.chat 保存所有聊天记录（跨刷新不丢）；
    2. 脚本每次重跑：先画历史消息 -> 底部显示 st.chat_input 输入框；
    3. 用户发来新消息 -> 取最近几轮问答当上下文 -> 调 Agent 回答 -> 存回 chat。

防前端报错（NotFoundError: removeChild）的原则仍然延续：
    运行过程中只"追加"新元素，从不反复清空已画好的内容；只用标准组件。
"""

import streamlit as st

from agent import run_agent

# ---------------- 页面基础设置 ----------------
st.set_page_config(page_title="ReAct 智能助手", page_icon="🤖")
st.title("🤖 ReAct 智能助手")
st.caption("支持连续追问：比如先问\"北京今天天气怎么样\"，再问\"那上海呢？\"")

# 侧边栏：工具介绍 + 清空对话按钮
with st.sidebar:
    st.header("🧰 Agent 的三个工具")
    st.markdown(
        "- **search** —— 联网搜索资料\n"
        "- **read_local_file** —— 读取本地 .txt / .md 文件\n"
        "- **get_weather** —— 查询城市天气\n\n"
        "模型会根据你的问题，自己判断该用哪个。"
    )
    if st.button("🗑️ 清空对话"):
        st.session_state.chat = []

# ---------------- 聊天记录的"跨刷新记忆" ----------------
# 每条消息形如 {"role": "user" 或 "assistant", "content": "消息内容"}
if "chat" not in st.session_state:
    st.session_state.chat = []

# ---------------- 第 1 步：先把历史聊天记录画出来 ----------------
# 最新一条助手回答的下面放一个下载按钮，方便把报告存成 .md 文件
for i, msg in enumerate(st.session_state.chat):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        is_latest_answer = msg["role"] == "assistant" and i == len(st.session_state.chat) - 1
        if is_latest_answer:
            st.download_button(
                "⬇️ 下载这条回答（.md）",
                data=msg["content"],
                file_name="report.md",
                mime="text/markdown",
                key=f"dl_history_{i}",  # key 必须唯一：不然历史循环和下面新回答各画一个按钮时，ID 撞车报错
            )

# ---------------- 第 2 步：底部输入框，处理新消息 ----------------
prompt = st.chat_input("输入你的问题，例如：北京今天天气怎么样？")
if prompt:
    # 保险：如果上一轮 Agent 出错没回答（聊天记录停在 user），把那条没回答的问题丢掉，
    # 保证记录永远是"用户 / 助手"一问一答交替排列（大模型接口要求必须交替）
    if st.session_state.chat and st.session_state.chat[-1]["role"] == "user":
        st.session_state.chat.pop()

    # 取最近 4 条（= 两轮问答）作为上下文传给 Agent，让它能看懂追问。
    # 传太多旧记录会浪费字数、拖慢速度；上下文必须从"用户提问"开始（接口要求交替排列）
    history = st.session_state.chat[-4:]
    while history and history[0]["role"] != "user":
        history.pop(0)

    # 1) 把用户的新消息画出来，并记进聊天记录
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2) 调用 Agent 生成回答（运行过程实时显示在助手的气泡里）
    with st.chat_message("assistant"):
        with st.status("⏳ Agent 运行中……", expanded=True) as status:
            counter = [0]  # 步骤计数。用列表包一层，函数里面才能修改它

            def on_step(kind, text):
                """Agent 每走一步，就往气泡里追加一个标准组件（只追加、不清空）。"""
                counter[0] += 1
                if kind == "round":
                    st.markdown(f"#### 📍 {text}")
                elif kind == "thought":
                    with st.expander(f"🤔 第 {counter[0]} 步 · 模型思考", expanded=True):
                        st.text(text)
                elif kind == "tool":
                    st.markdown(f"🔧 {text}")
                elif kind == "observation":
                    with st.expander(f"📄 第 {counter[0]} 步 · 工具结果", expanded=False):
                        st.text(text)
                elif kind == "note":
                    st.caption(f"💡 {text}")

            try:
                # 把最近几轮问答 history 一起传给 Agent —— 这是它能"接着聊"的关键
                report = run_agent(prompt, on_step=on_step, history=history)
                # 结束时只改状态标签，不收起面板，避免大块 DOM 重建
                status.update(label="✅ 运行完成", state="complete")
            except Exception as e:
                st.error(f"运行出错了：{e}")
                report = None

        # 3) 回答成功 -> 显示报告、存进聊天记录、给下载按钮；失败 -> 不存，等用户重问
        if report:
            st.markdown(report)
            st.session_state.chat.append({"role": "assistant", "content": report})
            st.download_button(
                "⬇️ 下载这条回答（.md）",
                data=report,
                file_name="report.md",
                mime="text/markdown",
                key=f"dl_live_{len(st.session_state.chat)}",  # key 唯一，理由同上
            )
