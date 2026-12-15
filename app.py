"""
app.py —— 网页版入口：聊天式界面 + 会话持久化 + 高风险工具人工审批

运行方式：在命令行里执行
    streamlit run app.py
然后浏览器会自动打开 http://localhost:8501

这个版本比之前多了两件事：
    1. 会话持久化：聊天记录通过 storage.py 存进本地数据库 chat_history.db，
       关掉网页再打开，最近 20 条记录会自动恢复。
    2. 人工审批：模型想写文件（save_note）时不直接执行，而是页面弹审批卡片，
       用户点「批准执行」才真正写入，点「拒绝」就把拒绝结果告诉模型。
       实现原理：审批函数抛出 ApprovalNeeded 异常让 Agent 流程暂停，
       用户选择后，把审批结果当作 Observation 传回给 Agent 继续跑（resume 模式）。
"""

import streamlit as st

from agent import ApprovalNeeded, run_agent
from storage import clear_all, load_recent_messages, pop_last_message, save_message
from tools import save_note

# ---------------- 页面基础设置 ----------------
st.set_page_config(page_title="ReAct 智能助手", page_icon="🤖")
st.title("🤖 ReAct 智能助手")
st.caption("支持连续追问；写入文件等高风险操作会先弹卡片等你批准。")


def make_on_step():
    """造一个"过程播报"函数：Agent 每走一步，就往页面追加一个小块（只追加、不清空）。"""
    counter = [0]  # 步骤计数。用列表包一层，函数里面才能修改它

    def on_step(kind, text):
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

    return on_step


def web_approval(filename, content, messages):
    """网页版的审批函数：不真执行，而是抛出 ApprovalNeeded 异常让 Agent 暂停。

    异常里带着恢复流程所需的全部信息（对话记录快照 + 待写入的文件名和内容），
    app.py 会在别处接住它、展示审批卡片。
    """
    raise ApprovalNeeded(messages=list(messages), filename=filename, content=content)


def run_and_record(prompt=None, history=None, resume=None):
    """在"助手气泡"里运行 Agent，成功的话把回答存进聊天记录和数据库。

    返回值：
        True  -> 正常出了最终回答
        False -> 中途暂停，等待人工审批（已把待审批信息存进 session_state）
        None  -> 运行出错（已在页面上显示错误）
    """
    with st.chat_message("assistant"):
        with st.status("⏳ Agent 运行中……", expanded=True) as status:
            try:
                report = run_agent(
                    prompt,
                    on_step=make_on_step(),
                    history=history,
                    ask_approval=web_approval,  # 高风险工具 -> 走网页审批
                    resume=resume,
                )
                status.update(label="✅ 运行完成", state="complete")
            except ApprovalNeeded as e:
                # 模型想写文件 -> 存下待审批信息，流程暂停（页面稍后会显示审批卡片）
                status.update(label="🔐 暂停：等待人工审批", state="complete")
                st.session_state.pending_approval = {
                    "messages": e.messages,
                    "filename": e.filename,
                    "content": e.content,
                }
                return False
            except Exception as e:
                status.update(label="❌ 运行出错", state="error", expanded=False)
                st.error(f"运行出错了：{e}")
                return None

        # 成功：显示报告、存进聊天记录和数据库、给下载按钮
        st.markdown(report)
        st.session_state.chat.append({"role": "assistant", "content": report})
        save_message("assistant", report)
        st.download_button(
            "⬇️ 下载这条回答（.md）",
            data=report,
            file_name="report.md",
            mime="text/markdown",
            key=f"dl_live_{len(st.session_state.chat)}",
        )
    return True


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.header("🧰 Agent 的四个工具")
    st.markdown(
        "- **search** —— 联网搜索资料\n"
        "- **read_local_file** —— 读取项目内的 .txt / .md 文件\n"
        "- **get_weather** —— 查询城市天气\n"
        "- **save_note** —— 保存笔记（⚠️ 高风险，写入前需要你批准）"
    )
    if st.button("🗑️ 清空对话"):
        st.session_state.chat = []
        st.session_state.pop("pending_approval", None)
        clear_all()  # 数据库里的记录也一起清掉

# ---------------- 聊天记录：session_state + 数据库 ----------------
# 每条消息形如 {"role": "user"/"assistant", "content": "内容"}
# 第一次打开网页（session_state 为空）时，从数据库恢复最近 20 条 —— 这就是会话持久化
if "chat" not in st.session_state:
    st.session_state.chat = load_recent_messages(20)

# ---------------- 第 1 步：画出历史聊天记录 ----------------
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
                key=f"dl_history_{i}",
            )

# ---------------- 第 2 步：待审批卡片（如果有） ----------------
pending = st.session_state.get("pending_approval")
if pending:
    approved = None  # None=还没点；True=批准；False=拒绝
    with st.chat_message("assistant"):
        st.warning(f"🔐 Agent 想把下面的内容写入文件「{pending['filename']}」，等你批准")
        st.text(pending["content"])
        col_yes, col_no = st.columns(2)
        if col_yes.button("✅ 批准执行", type="primary", key="approve_yes"):
            approved = True
        if col_no.button("❌ 拒绝", key="approve_no"):
            approved = False

    if approved is not None:
        # 用户做了选择：批准就真写文件，拒绝就生成"已拒绝"的说明，
        # 然后都当作 Observation 传回给 Agent，从暂停的地方继续跑
        if approved:
            observation = save_note(pending["filename"], pending["content"])
        else:
            observation = "用户拒绝了这个写入操作。不要再尝试写入，基于已有资料完成任务即可。"
        st.session_state.pop("pending_approval", None)  # 卡片消失

        if not run_and_record(resume={
            "messages": pending["messages"],
            "observation": observation,
        }):
            # Agent 续跑时又发起了新的写入请求 -> 刷新页面显示新的审批卡片
            st.rerun()

# ---------------- 第 3 步：底部输入框，处理新消息 ----------------
prompt = st.chat_input(
    "输入你的问题，例如：北京今天天气怎么样？",
    disabled=bool(st.session_state.get("pending_approval")),  # 有待审批时先处理审批
)
if prompt:
    # 保险：上一轮如果出错没回答（记录停在 user），把那条没回答的消息从页面和数据库撤掉，
    # 保证记录永远"用户 / 助手"交替排列（大模型接口要求必须交替）
    if st.session_state.chat and st.session_state.chat[-1]["role"] == "user":
        st.session_state.chat.pop()
        pop_last_message()

    # 取最近 4 条（两轮问答）当上下文传给 Agent，让它能看懂追问
    history = st.session_state.chat[-4:]
    while history and history[0]["role"] != "user":
        history.pop(0)

    # 用户的新消息：先画出来、存进数据库
    st.session_state.chat.append({"role": "user", "content": prompt})
    save_message("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    # 调用 Agent 生成回答
    result = run_and_record(prompt=prompt, history=history)

    if result is False:
        # 触发了审批暂停 -> 刷新页面，让审批卡片显示出来
        st.rerun()
    if result is None:
        # 出错 -> 把这条没有得到回答的用户消息从页面和数据库里撤掉
        st.session_state.chat.pop()
        pop_last_message()
