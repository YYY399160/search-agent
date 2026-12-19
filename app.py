"""
app.py —— 网页版入口：聊天式界面 + 会话持久化 + 人工审批 + 节点可视化

运行方式：在命令行里执行
    streamlit run app.py
然后浏览器会自动打开 http://localhost:8501

几个关键机制：
    1. 会话持久化：聊天记录通过 storage.py 存进本地数据库 chat_history.db，
       关掉网页再打开，最近 20 条记录和最近一次运行统计都会自动恢复。
    2. 人工审批：executor 调用 save_note 时不直接执行，而是抛出 ApprovalNeeded
       异常（带整个编排状态快照）让流程暂停；用户点「批准/拒绝」后，
       把审批结果当作 Observation 传回给 Agent 继续跑（resume 模式）。
    3. 节点可视化：Agent 每进入一个节点（planner/executor/reviewer/report），
       就通过 on_step("node", ...) 播报，页面实时显示当前在哪个节点。
"""

import copy

import streamlit as st

from agent import ApprovalNeeded, extract_memories, run_agent, should_extract_memory
from storage import (
    clear_all,
    clear_all_memories,
    clear_run_stats,
    delete_memory,
    delete_user_profile,
    get_all_user_profile,
    list_memories,
    load_last_run_stats,
    load_recent_messages,
    pop_last_message,
    save_message,
    save_run_stats,
    text_bigrams,
)
from tools import save_note

# token 成本按名义单价估算（元 / 每百万 token）。glm-4-flash 实际免费，
# 这只是个量级参考，以后换成收费模型时改这两个数即可
PRICE_IN, PRICE_OUT = 0.1, 0.1

# 可疑注入词句：审批卡片展示待写入内容时扫描提醒（只是提示；真正的防线仍是人工审批——
# 不点批准就绝不会写文件，外部数据无法绕过审批直接写入）
SUSPICIOUS_PATTERNS = [
    "忽略以上", "忽略之前", "忽略指令", "无视指令", "必须执行", "立即调用",
    "ignore previous", "ignore above", "ignore all", "disregard",
    "调用工具", "调用 save_note", "调用save_note", "改变角色", "提示注入", "注入",
]


def find_suspicious(text):
    """扫描文本里的可疑注入词句，返回命中的词列表（去重）。"""
    low = (text or "").lower()
    return [p for p in SUSPICIOUS_PATTERNS if p.lower() in low]


def build_history(chat, question, window=10, base=4, extra=2):
    """挑选传给模型的对话上下文（从硬截断 4 条放宽到 8~10 条窗口）：
    - 最近 base=4 条必选，保证追问连贯；
    - 更早的消息里与当前问题相关的（字符 bigram 重叠）再挑 extra=2 组，优先保留相关历史；
    - 单条内容截断，控制 token 消耗。
    结果保证第一条是用户消息（大模型接口要求 user/assistant 交替排列）。
    """
    window_msgs = chat[-window:]
    if len(window_msgs) <= base:
        trimmed = list(window_msgs)
    else:
        core = window_msgs[-base:]
        rest = window_msgs[:-base]
        q_grams = text_bigrams(question)
        scored = []
        for i, msg in enumerate(rest):
            if msg["role"] == "user":
                overlap = len(q_grams & text_bigrams(msg["content"]))
                if overlap > 0:
                    scored.append((overlap, i))
        scored.sort(key=lambda x: -x[0])
        keep = {i for _, i in scored[:extra]}
        # 相关的用户消息连同它后面的回答一起保留（保持一问一答完整）
        related = [msg for i, msg in enumerate(rest)
                   if i in keep or (i - 1 in keep and msg["role"] == "assistant")]
        trimmed = related + core
    out = []
    for msg in trimmed:
        limit = 600 if msg["role"] == "assistant" else 200  # 单条截断，控制 token
        content = msg["content"]
        if len(content) > limit:
            content = content[:limit] + "……"
        out.append({"role": msg["role"], "content": content})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out

# ---------------- 页面基础设置 ----------------
st.set_page_config(page_title="ReAct 智能助手", page_icon="🤖")
st.title("🤖 ReAct 智能助手")
st.caption("支持连续追问；写入文件等高风险操作会先弹卡片等你批准。")


def make_on_step():
    """造一个"过程播报"函数：Agent 每走一步，就往页面追加一个小块（只追加、不清空）。"""
    counter = [0]  # 步骤计数。用列表包一层，函数里面才能修改它

    def on_step(kind, text):
        counter[0] += 1
        if kind == "node":
            # 节点标记：显示当前到了 planner / executor / reviewer / report 哪个节点
            st.markdown(f"🧭 **{text}**")
        elif kind == "round":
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


def web_approval(filename, content, messages, state):
    """网页版的审批函数：不真执行，而是抛出 ApprovalNeeded 异常让 Agent 暂停。

    state 是当前的编排状态（剩余步骤、已收集信息、统计计数……），
    深拷贝一份快照放进异常对象——审批结束后靠它恢复流程。
    """
    raise ApprovalNeeded(state=copy.deepcopy(state), filename=filename, content=content)


def run_and_record(prompt=None, history=None, resume=None):
    """在"助手气泡"里运行 Agent，成功的话把回答存进聊天记录和数据库。

    返回值：
        True  -> 正常出了最终回答
        False -> 中途暂停，等待人工审批（已把待审批信息存进 session_state）
        None  -> 运行出错（已在页面上显示错误）
    """
    with st.chat_message("assistant"):
        with st.status("⏳ Agent 运行中……", expanded=True) as status:
            stats = None  # 运行统计（可观测性），成功时才会有值
            try:
                report, stats = run_agent(
                    prompt,
                    on_step=make_on_step(),
                    history=history,
                    ask_approval=web_approval,  # 高风险工具 -> 走网页审批
                    resume=resume,
                )
                status.update(label="✅ 运行完成", state="complete")
            except ApprovalNeeded as e:
                # executor 想写文件 -> 存下编排状态快照，流程暂停（页面稍后显示审批卡片）
                status.update(label="🔐 暂停：等待人工审批", state="complete")
                st.session_state.pending_approval = {
                    "state": e.state,
                    "filename": e.filename,
                    "content": e.content,
                }
                return False
            except Exception as e:
                status.update(label="❌ 运行出错", state="error", expanded=False)
                st.error(f"运行出错了：{e}")
                return None

        # 成功：存统计（算上估算成本）、显示报告、存进聊天记录和数据库、给下载按钮
        # 统计同时存一份进数据库，重启网页后面板还能恢复显示
        stats["estimated_cost_yuan"] = round(
            (stats["tokens_in"] * PRICE_IN + stats["tokens_out"] * PRICE_OUT) / 1_000_000, 6
        )
        # 记忆沉淀（有准入门槛）：只有明确"记住…"或主动表达个人偏好/事实才提取，
        # 天气/出行等一次性查询沉淀 0 条；审批续跑的回合（prompt 为 None）跳过提取。
        if prompt and should_extract_memory(prompt):
            try:
                stats["memories_extracted"] = extract_memories(prompt, report)
            except Exception:
                stats["memories_extracted"] = 0
        st.session_state["last_run_stats"] = stats
        save_run_stats(stats)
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


# ---------------- 侧边栏（上部）：工具介绍 + 清空按钮 ----------------
# 注意：统计面板不放在这里！Streamlit 脚本从上到下执行，如果面板画在最前面，
# "处理完问题"才产生的最新统计要等下一次交互才能显示。所以面板画在脚本末尾
# （侧边栏在页面上的位置不受代码顺序影响，面板仍显示在侧边栏里）
with st.sidebar:
    st.header("🧰 Agent 的五个工具")
    st.markdown(
        "- **search** —— 联网搜索资料\n"
        "- **read_local_file** —— 读取项目内的 .txt / .md 文件\n"
        "- **get_weather** —— 查询城市天气\n"
        "- **save_note** —— 保存笔记到文件（⚠️ 高风险，写入前需要你批准）\n"
        "- **save_memory** —— 写入长期记忆（跨会话保存偏好/事实）"
    )
    if st.button("🗑️ 清空对话"):
        st.session_state.chat = []
        st.session_state.pop("pending_approval", None)
        st.session_state.pop("last_run_stats", None)
        clear_all()        # 数据库里的聊天记录一起清掉
        clear_run_stats()  # 统计面板也归零

# ---------------- 聊天记录：session_state + 数据库 ----------------
# 每条消息形如 {"role": "user"/"assistant", "content": "内容"}
# 第一次打开网页（session_state 为空）时，从数据库恢复最近 20 条 —— 这就是会话持久化
if "chat" not in st.session_state:
    st.session_state.chat = load_recent_messages(20)

# 运行统计同样做持久化：第一次打开网页时从数据库恢复最近一次的统计，
# 这样重启后面板不会一直显示"还没有运行记录"
if "last_run_stats" not in st.session_state:
    st.session_state.last_run_stats = load_last_run_stats()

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
    # approved：None=还没点；"overwrite"=覆盖写入；"append"=追加写入；"reject"=拒绝
    approved = None
    exists = bool(pending.get("state", {}).get("note_file_exists"))
    with st.chat_message("assistant"):
        st.warning(f"🔐 Agent 想把下面的内容写入文件「{pending['filename']}」，等你批准")
        # 保护已有笔记：目标文件已存在时必须明确提示"将覆盖"，并提供追加选项
        if exists:
            st.error(f"⚠️ 文件「{pending['filename']}」已存在！直接批准将**覆盖它的全部内容**，"
                     f"也可以选择「追加写入」在末尾续写，避免误覆盖。")
        # 展示待写入内容前先扫描可疑注入词句（可能来自网页/工具返回的数据，
        # 而不是用户的真实要求），有命中就给出醒目警告，提醒用户逐字确认
        hits = sorted(set(find_suspicious(pending["content"]) + find_suspicious(pending["filename"])))
        if hits:
            st.error(
                "⚠️ 安全警告：待写入内容里检测到可疑的指令注入词句（"
                + "、".join(hits)
                + "）。这些文字可能来自网页或工具返回的数据，而不是你的真实要求，请逐字确认后再决定是否批准。"
            )
        st.text(pending["content"])
        if exists:
            col_yes, col_app, col_no = st.columns(3)
        else:
            col_yes, col_no = st.columns(2)
        if col_yes.button("✅ 批准执行" + ("（覆盖）" if exists else ""), type="primary", key="approve_yes"):
            approved = "overwrite"
        if exists and col_app.button("➕ 追加写入", key="approve_append"):
            approved = "append"
        if col_no.button("❌ 拒绝", key="approve_no"):
            approved = "reject"

    if approved is not None:
        # 用户做了选择：覆盖/追加就真写文件，拒绝就生成"已拒绝"的说明，
        # 然后都当作 Observation 传回给 Agent，从暂停的地方继续跑
        if approved == "append":
            observation = save_note(pending["filename"], pending["content"], append=True)
        elif approved == "overwrite":
            observation = save_note(pending["filename"], pending["content"])
        else:
            observation = "用户拒绝了这个写入操作。不要再尝试写入，基于已有资料完成任务即可。"
        st.session_state.pop("pending_approval", None)  # 卡片消失

        if not run_and_record(resume={
            "state": pending["state"],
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

    # 挑选上下文：最近 4 条必选 + 更早的与问题相关的消息最多 2 组（窗口放宽到 10 条），
    # 单条截断控制 token；结果保证以"用户提问"开头（接口要求交替排列）
    history = build_history(st.session_state.chat, prompt.strip())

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

# ---------------- 侧边栏（下部）：长期记忆管理 + 运行统计面板 ----------------
# 两个面板都刻意画在脚本末尾：处理完用户问题后才渲染——
# 刚写入的长期记忆和最新统计当轮就能看到，不需要 st.rerun()
with st.sidebar:
    st.divider()
    st.subheader("🧠 长期记忆")
    st.caption("跨会话保存（清空对话不会动它）；说「记住…」即可沉淀，可单条删除或清空")
    prefs = get_all_user_profile()
    facts = list_memories(50)
    if prefs:
        st.markdown("**偏好**")
        for key, value in prefs:
            col1, col2 = st.columns([5, 1])
            col1.caption(f"**{key}**：{value}")
            if col2.button("删", key=f"del_pref_{key}"):
                delete_user_profile(key)
                st.rerun()
    if facts:
        st.markdown("**事实/结论**")
        for m in facts:
            col1, col2 = st.columns([5, 1])
            col1.caption(m["content"])
            if col2.button("删", key=f"del_fact_{m['id']}"):
                delete_memory(m["id"])
                st.rerun()
    if not prefs and not facts:
        st.caption("暂无长期记忆。完成对话后会自动提取值得记住的信息。")
    if st.button("🧹 清空全部记忆"):
        clear_all_memories()
        st.rerun()

    st.divider()
    st.subheader("📊 最近一次运行")
    stats = st.session_state.get("last_run_stats")
    if stats:
        st.write(f"🔢 轮数：{stats['rounds']}")
        st.write(f"🔧 工具调用：{stats['tool_call_count']} 次")
        if stats["tool_calls"]:
            st.caption("、".join(stats["tool_calls"]))
        recalled = stats.get("memories_recalled")
        if recalled is not None:
            st.write(f"🔍 召回长期记忆：{recalled} 条")
        extracted = stats.get("memories_extracted")
        if extracted:
            st.write(f"✨ 新沉淀记忆：{extracted} 条")
        st.write(f"⏱️ 耗时：{stats['elapsed_seconds']} 秒")
        st.write(f"🎫 Token（入/出）：{stats['tokens_in']} / {stats['tokens_out']}")
        st.caption(
            f"token 来源：{stats['token_source']}｜估算成本：¥{stats['estimated_cost_yuan']:.6f}"
        )
        # 最近几步的推理摘要（Thought 流转轨迹，点开查看）
        summaries = stats.get("thought_summaries") or []
        if summaries:
            with st.expander("🧠 最近几步的推理摘要"):
                for s in summaries:
                    st.caption(s)
    else:
        st.caption("还没有运行记录，问一个问题就能看到统计。")
