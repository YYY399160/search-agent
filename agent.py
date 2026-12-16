"""
agent.py —— 核心编排：轻量多智能体（planner → executor → reviewer），手写不依赖 LangChain

三个职责明确的节点（就是三个普通函数，模型各管一段）：
    planner(user_query, history)      规划节点：把问题拆成 1~3 个待办步骤
    executor_step(step, ...)          执行节点：按步骤选工具并执行，得到观察结果
    reviewer(user_query, collected)   审查节点：检查信息是否充分，不足则给出补充建议

编排流程（run_agent 把三个节点串起来）：
    planner 拆步骤 → executor 逐步执行 → reviewer 审查
    ├─ 信息足够（或达到 MAX_STEPS 上限）→ 最终整理出报告
    └─ 信息不足 → 带着补充建议回到 planner 追加步骤，继续执行（最多审查 2 次，防打转）

继续生效的旧机制：
    MAX_STEPS 最大轮数、save_note 人工审批（ApprovalNeeded 异常 + resume 恢复）、
    tools.py 的文件白名单、聊天历史、过程播报 on_step、运行统计 stats
"""

import os
import re      # 标准库：正则表达式（解析 planner 输出的步骤列表用）
import time    # 标准库：计时（统计每次运行耗时用）

import anthropic
from dotenv import load_dotenv

from tools import search, read_local_file, get_weather, save_note  # tools.py 里的四个工具

# ---------------- 基础配置 ----------------
load_dotenv()  # 读取 .env 文件，把里面的键值对加载成环境变量

MODEL = "glm-4-flash"  # 智谱的免费模型，不需要余额就能调用。
# 如果你的智谱账户充值了，可以改成 "glm-4"（效果更好）或 "glm-3-turbo"。
MAX_STEPS = 3     # 最多执行几步工具调用（executor 的硬上限，防止无限循环/超支）
MAX_REVIEW = 2    # reviewer 最多审查几次（信息仍不足也强制收尾，防止打转）
MAX_TOKENS = 4000  # 限制模型单次回复的最大长度

client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"),   # 从 .env 里读，密钥不要写死在代码里
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
)

# ---------------- 各节点的提示词：告诉每个"角色"它的游戏规则 ----------------

PLANNER_PROMPT = """你是规划师（planner）。把用户的问题拆解成 1~3 个具体、可执行的待办步骤，交给执行者逐步完成。

执行者可用的工具（步骤要落到这些能力上）：
- search：联网搜索资料
- read_local_file：读取项目目录内的 .txt / .md 文件
- get_weather：查询城市天气
- save_note：保存笔记到文件（高风险，需要人工批准）

要求：
1. 每个步骤一行，以 "- " 开头，写清楚"做什么、用什么工具"。
2. 步骤宁少勿多：能用 1 步完成就不要拆多步（例如查一个城市的天气就是 1 步 get_weather）；
   只有确实需要多个环节的复杂问题才拆 2~3 步；步骤之间不要重复。
3. 如果问题简单到不需要任何工具（比如概念解释、闲聊问答），
   就只输出一行：- 直接回答（不调用工具）
4. save_note 必须慎用：只有用户明确说出"保存""写入文件""记下来""存成笔记"
   这类要求时，才允许规划 save_note 步骤；用户只是要建议、解释或回答时，
   一律不要规划写文件的步骤（回答会直接显示在聊天里，不需要存文件）。
5. 只输出步骤列表，不要输出其他解释。"""

EXECUTOR_PROMPT = """你是执行者（executor）。你的任务：完成交给你的【当前要执行的步骤】，可以借助四个工具。

【概念说明】本项目采用 ReAct 模式（Reasoning + Acting，推理 + 行动）：
模型先输出 Thought（推理思考），再输出 Action（调用工具行动），
程序把工具结果作为 Observation（观察）喂回模型，循环往复直到解决问题。
如果用户问起 ReAct 是什么，必须按这个定义回答（ReAct = Reasoning + Acting，
即"推理 + 行动"，核心是 Thought → Action → Observation 的循环），
不要自行编造其他展开方式（比如 recognise/analyze/act 都是错的）。

1. search —— 联网搜索（查网上的资料、新闻、最新信息）。
   Action Input 填搜索关键词，例如：人工智能 发展现状
2. read_local_file —— 读取本地文件。只允许读取项目目录内的 .txt / .md 文件，其他路径会被安全机制拒绝。
   Action Input 填文件路径，例如：notes.md
3. get_weather —— 查询天气。
   Action Input 填城市名，例如：北京 或 Beijing
4. save_note —— 保存笔记到文件（高风险操作，写入前需要人工批准；如果被拒绝，不要反复重试）。
   Action Input 格式：文件名 | 内容（写在一行里，内容中换行的地方用 \\n 两个字符代替）
   调用条件（必须同时满足）：用户明确说出"保存""写入文件""记下来""存成笔记"这类要求。
   用户只是要建议、解释或回答时，绝对不要调用它——把内容直接写在回复里即可，
   聊天界面会显示你的回答，不需要、也不要主动帮你存成文件。

每次回复严格按以下格式输出（三行缺一不可）：
Thought: 简短思考——这一步该怎么完成？
Action: 工具名（search / read_local_file / get_weather / save_note 之一）
Action Input: 该工具需要的参数

注意：
1. 你只负责当前这一步，不要越界去做其他步骤的事。
2. 如果这一步不需要任何工具就能完成（比如概念解释、直接问答），
   就输出 Action: finish（Action Input 填 -），并把你的直接回答写在 Thought 里。
3. 如果这一步确实要求保存笔记（即用户明确要求过保存/写入/记笔记），必须真的调用
   save_note 工具去执行，不要用 finish 或"直接回答"来代替——内容不会自动存进文件；
   反过来，用户没有明确要求保存时，也绝不要主动调用 save_note。
4. 一次只调用一个工具，参数必须写在 Action Input 这一行里。"""

REVIEWER_PROMPT = """你是审查员（reviewer）。对照用户的原始问题，检查已收集的信息是否足以整理出完整的最终回答。

只按以下格式输出（不要输出其他内容）：
VERDICT: enough（信息足够）或 insufficient（信息不足）
SUGGESTION: 信息不足时，用一句话说明还缺什么、该补充什么；信息足够时写 -

判断标准：
1. 信息能覆盖用户问题的核心诉求就算 enough；只有缺关键数据、存在明显空白才算 insufficient。
2. 纯概念解释、常识问答类问题：不需要外部工具和资料，只要已收集的信息里
   包含对问题的直接回答（哪怕比较简短），就直接判 enough。
3. 绝不要建议追加"直接回答（不调用工具）"这类步骤——它们不产生新信息，属于冗余；
   需要补充时，建议必须是"调用某个工具去获取某类资料"，而不是让模型凭空再答一遍。"""

SYSTEM_REPORT = "你是一个资料整理助手，擅长把零散的搜索资料整理成结构清晰的 Markdown 文档。"

FINISH_PROMPT = """【整理指令】资料搜集阶段结束，不要再输出 Action。

请根据上面所有 Observation 中的资料，输出最终整理结果，必须包含两部分：

# 一、资料大纲
用 Markdown 的多级标题和列表，把这个主题的知识框架有条理地整理出来。

# 二、表格
用 Markdown 表格整理关键信息。先判断资料涉及几个对象，再选格式：
1. 只涉及一个对象（比如只查了一个城市的天气、只读了一份文件）：
   输出两列的单对象汇总表——第一列是"维度/项目"，第二列填这个对象对应的信息。
   不要输出多列对比表，更不要留"其他城市/其他对象"之类的空列。
2. 涉及两个及以上对象（比如多个城市、多种方案、多个工具）：
   输出多列对比表——第一列是对比维度，其余每列对应一个对象。

两种格式都必须严格遵守：
- 表格里只填资料中真实出现的信息。资料里没有的维度，直接删掉那一行，
  绝不填"此处填写""待补充""无详细信息""[需补充]"之类的占位文字。
- 不要为了凑满行数或列数编造资料里没有的内容。

要求：只依据工具返回的资料，条理清晰，直接输出 Markdown 内容。"""


# ---------------- 基础函数 ----------------

def _estimate_tokens(text):
    """粗略估算一段文本的 token 数（API 没返回真实用量时的兜底方案）。

    没有精确换算公式：中文约 1.5 字折 1 个 token，英文约 4 字符折 1 个。
    混合场景统一按"2 字符 ≈ 1 token"取折中值，只求量级正确，不追求精确。
    """
    return max(1, len(text) // 2)


def call_model(messages, system):
    """调用大模型。返回 (回复文本, token用量) 元组。

    token用量形如 {"in": 输入token数, "out": 输出token数, "real": 是否来自API真实统计}：
    - API 返回了 usage 字段就用真实值（real=True）
    - 没返回就按字符数粗略估算（real=False）
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=messages,
    )
    # response.content 是内容块列表（可能有 text / thinking 等类型），
    # 这里只取出文本块并拼接成完整回复
    text = "".join(block.text for block in response.content if block.type == "text")

    usage = getattr(response, "usage", None)
    if usage is not None and getattr(usage, "input_tokens", None) is not None:
        token_usage = {
            "in": usage.input_tokens,
            "out": getattr(usage, "output_tokens", 0) or 0,
            "real": True,
        }
    else:
        # 没拿到真实用量：输入按"系统提示词 + 全部对话"估，输出按回复文本估
        input_text = system + "".join(m["content"] for m in messages)
        token_usage = {
            "in": _estimate_tokens(input_text),
            "out": _estimate_tokens(text),
            "real": False,
        }
    return text, token_usage


def parse_action(text):
    """从模型回复文本里解析出 Action（工具名）和 Action Input（工具参数）。

    解析不到就返回 (None, None)，调用方据此判断模型是否不再想用工具。
    """
    action = None
    action_input = None
    for line in text.splitlines():
        line = line.strip().replace("：", ":")  # 统一全角冒号，防止模型输出 "Action："
        if line.startswith("Action:"):
            action = line[len("Action:"):].strip()
        elif line.startswith("Action Input:"):
            action_input = line[len("Action Input:"):].strip()
    if action_input:
        action_input = action_input.strip(" \t\"'“”")  # 去掉参数两边可能带的引号
    return action, action_input


# ---------------- 人工审批（高风险工具 save_note 专用） ----------------

class ApprovalNeeded(Exception):
    """网页版专用异常：executor 调用高风险工具（写文件）时，流程需要暂停，
    等用户在网页上点「批准执行 / 拒绝」。

    state 里装着整个编排状态的快照（剩余步骤、已收集信息、统计计数……），
    审批结束后用它恢复流程——这是多节点编排能"暂停再继续"的关键。
    """

    def __init__(self, state, filename, content):
        self.state = state            # 编排状态快照（恢复时要接着用）
        self.filename = filename      # 模型想写入的文件名
        self.content = content        # 模型想写入的内容
        super().__init__(f"等待人工审批：模型请求写入文件「{filename}」")


def _cli_approval(filename, content, messages, state):
    """命令行版的人工审批：在终端里打印待写入内容，让用户按 y / 其他键决定。

    messages 和 state 两个参数是为了和网页版审批函数保持同一签名
    （run_agent 里两者可以互换），命令行版用不到它们。
    """
    print(f"\n[需要人工审批] 模型想把下面的内容写入文件「{filename}」：")
    print("-" * 40)
    print(content[:800] + ("……（内容过长已截断显示）" if len(content) > 800 else ""))
    print("-" * 40)
    answer = input("批准写入吗？输入 y 批准，其他任意内容拒绝：").strip().lower()
    return answer == "y"


# ---------------- 三个节点：planner / executor / reviewer ----------------

def _fmt_history(history, max_items=4, per_item=150):
    """把聊天历史格式化成给模型看的文本（每条截断，防止提示词过长）。"""
    if not history:
        return "（无）"
    lines = []
    for m in history[-max_items:]:
        role = "用户" if m["role"] == "user" else "助手"
        content = m["content"][:per_item] + ("…" if len(m["content"]) > per_item else "")
        lines.append(f"{role}：{content}")
    return "\n".join(lines)


def _fmt_collected(collected, per_item=400):
    """把已收集的 (步骤, 结果) 列表格式化成给模型看的文本。"""
    if not collected:
        return "（暂无）"
    lines = []
    for i, (step, obs) in enumerate(collected, start=1):
        obs_short = obs[:per_item] + ("…" if len(obs) > per_item else "")
        lines.append(f"{i}. 步骤：{step}\n   结果：{obs_short}")
    return "\n".join(lines)


def planner(user_query, history, extra_hint=None, done_steps=None):
    """规划节点：把问题拆成 1~3 个待办步骤。

    参数：
        user_query  用户的问题（聊天追问时是原话）
        history     最近的聊天记录（让 planner 看懂"那上海呢？"这种追问）
        extra_hint  reviewer 的补充建议（第二次规划时传入，提示还缺什么）
        done_steps  已经执行过的步骤（避免规划出重复的）

    返回 (步骤列表, token用量)。步骤列表保证至少 1 条。
    """
    user_content = (
        f"【对话历史（最近几轮）】\n{_fmt_history(history)}\n\n"
        f"【用户当前问题】\n{user_query}"
    )
    if extra_hint:
        done_text = "；".join(done_steps or []) or "（无）"
        user_content += (
            f"\n\n【审查员认为还缺什么（补充建议）】\n{extra_hint}\n\n"
            f"【已经执行过的步骤（不要规划重复的）】\n{done_text}"
        )
    text, usage = call_model([{"role": "user", "content": user_content}], PLANNER_PROMPT)

    # 解析：取以 - * • 或 "数字." 开头的行，最多取 3 条
    steps = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"(?:^[-*•]|\d+[.、)])\s*(.+)", line)
        if m:
            step = m.group(1).strip()
            if step and step not in steps:
                steps.append(step)
        if len(steps) >= 3:
            break
    if not steps:
        # 模型没按格式输出：把整段回复当成一个步骤兜底
        steps = [text.strip()[:100] or "直接回答用户的问题"]
    return steps, usage


def executor_step(step, user_query, collected, ask_approval, state, emit=None):
    """执行节点：完成一个步骤——让模型选工具并执行，返回观察结果。

    参数：
        step          当前要执行的步骤（planner 拆出来的）
        user_query    用户原始问题（给模型做背景参考）
        collected     已收集的 (步骤, 结果) 列表（避免重复劳动）
        ask_approval  人工审批函数（save_note 用）
        state         编排状态（审批暂停时要快照带走的东西都放这里）
        emit          过程播报函数（可选，把模型的思考显示出来）

    返回 (观察结果, 实际调用的工具名或 None, token用量)。
    如果这一步不需要工具，观察结果就是模型的直接回答，工具名返回 None。
    save_note 走人工审批：网页版审批函数会抛出 ApprovalNeeded 让整个流程暂停。
    """
    user_content = (
        f"【用户原始问题】\n{user_query}\n\n"
        f"【当前要执行的步骤】\n{step}\n\n"
        f"【已经掌握的信息】\n{_fmt_collected(collected)}"
    )
    messages = [{"role": "user", "content": user_content}]
    text, usage = call_model(messages, EXECUTOR_PROMPT)
    if emit:
        emit("thought", text)  # 把模型的思考/决策过程播报出来

    action, action_input = parse_action(text)

    # 模型没发出工具指令（或输出 finish）-> 这一步不需要工具，回答就是结果
    if action is None:
        return text.strip() or "（模型没有给出有效结果）", None, usage
    tool_name = action.strip().lower()
    if tool_name in ("", "null", "none", "无", "finish", "done", "结束", "完成"):
        return text.strip() or "（模型没有给出有效结果）", None, usage

    # ---- 按工具名分发（安全机制都在 tools.py 里，这里只管调用） ----
    if tool_name == "search":
        observation = search(action_input)
    elif tool_name == "read_local_file":
        observation = read_local_file(action_input)
    elif tool_name == "get_weather":
        observation = get_weather(action_input)
    elif tool_name == "save_note":
        # 高风险工具：写入前必须人工批准（网页版在这里暂停等用户点按钮，
        # 命令行版在终端里问一次 y/n）。Action Input 约定：文件名 | 内容
        if "|" not in action_input:
            observation = (
                "save_note 的参数格式不对。正确格式：文件名 | 内容"
                "（用竖线 | 分隔，内容里的换行用 \\n 两个字符代替）。"
            )
        else:
            filename, note_content = action_input.split("|", 1)
            filename = filename.strip()
            note_content = note_content.strip().replace("\\n", "\n")
            if not note_content:
                observation = "save_note 失败：笔记内容是空的，请提供要保存的内容。"
            else:
                # 记下暂停时间点（恢复时从耗时里扣掉等待审批的时间）
                state["paused_at"] = time.time()
                if not ask_approval(filename, note_content, messages, state):
                    observation = "用户拒绝了这个写入操作。不要再尝试写入，基于已有资料完成任务即可。"
                else:
                    observation = save_note(filename, note_content)
    else:
        # 模型报了一个不存在的工具名 -> 把正确选项当结果返回
        observation = (
            f"没有名为「{action}」的工具。"
            "可用工具只有：search（联网搜索）、read_local_file（读本地文件）、"
            "get_weather（查天气）、save_note（保存笔记）。"
        )

    return observation, tool_name, usage


def reviewer(user_query, collected):
    """审查节点：检查信息是否足以回答用户的问题。

    返回 (verdict, suggestion, token用量)。
    verdict："enough"（足够，去整理报告）或 "insufficient"（不足，要补充）。
    suggestion：不足时的补充建议（一句话），足够时为空字符串。
    """
    user_content = (
        f"【用户原始问题】\n{user_query}\n\n"
        f"【已收集的信息】\n{_fmt_collected(collected, per_item=300)}"
    )
    text, usage = call_model([{"role": "user", "content": user_content}], REVIEWER_PROMPT)

    verdict = "enough"       # 解析不出来时默认"足够"，宁可少跑一轮也不无限打转
    suggestion = ""
    for line in text.splitlines():
        low = line.strip().lower()
        if low.startswith("verdict"):
            # 先判 insufficient（避免子串误判），再判 enough
            if "insufficient" in low or "不足" in line or "不充分" in line:
                verdict = "insufficient"
            elif "enough" in low or "足够" in line or "充分" in line:
                verdict = "enough"
        elif low.startswith("suggestion") and ":" in line:
            suggestion = line.split(":", 1)[1].strip()
    if verdict == "insufficient" and not suggestion:
        suggestion = "信息还不够充分，请补充必要的资料。"
    return verdict, suggestion, usage


# ---------------- 编排：把三个节点串成完整流程 ----------------

def run_agent(topic=None, on_step=None, history=None, ask_approval=None, resume=None):
    """运行完整的多节点流程（规划 -> 执行 -> 审查 -> 整理），返回 (报告, 统计) 元组。

    参数 on_step（可选）：过程播报函数，每走一步调用一次 on_step(kind, text)。
        kind 有 node（到了哪个节点）/ thought / tool / observation / note。
        不传则 print 到命令行（main.py 用法），传函数则交给网页版画到页面上。

    参数 history（可选）：之前的聊天记录（网页聊天模式的连续追问）。

    参数 ask_approval（可选）：save_note 的人工审批函数，
        调用方式 ask_approval(filename, content, messages, state)，返回 True/False。
        不传则用命令行终端确认。网页版传"抛出 ApprovalNeeded"的函数让流程暂停。

    参数 resume（可选）：审批结束后恢复流程：
        resume = {"state": 暂停时的编排状态快照, "observation": 审批结果文字}

    返回值 stats 形如：
        {"rounds": 执行步数, "tool_calls": [工具名...], "tool_call_count": 次数,
         "elapsed_seconds": 耗时, "tokens_in/out": token 数, "token_source": 来源}
    """

    def emit(kind, text):
        """把一步过程发出去：传了回调就走回调（网页版），没传就 print（命令行版）。"""
        if on_step is None:
            if kind == "node":
                print(f"\n[节点] {text}")
            elif kind == "thought":
                print(f"\n[模型思考]\n{text}")
            elif kind == "tool":
                print(f"\n[执行工具] {text}")
            elif kind == "observation":
                print(f"\n[工具结果]\n{text}")
            else:  # note
                print(f"\n[提示] {text}")
        else:
            on_step(kind, text)

    # ---------- 状态准备：全新运行 或 从审批暂停中恢复 ----------
    if resume is not None:
        snap = resume["state"]
        user_query = snap["user_query"]
        history = snap["history"]
        collected = list(snap["collected"])
        # 审批结果当作被暂停那一步的观察结果，接回流程
        collected.append((snap["current_step"], resume["observation"]))
        pending_steps = list(snap["remaining_steps"])
        rounds_used = snap["rounds_used"]
        stats = snap["stats"]
        # 被暂停的那一步一定是 save_note（只有它需要人工审批），
        # 它的工具调用记账发生在暂停之后，这里补回来，保证统计完整
        stats["tool_calls"].append("save_note")
        review_cycles = snap.get("review_cycles", 0)
        done_steps = [s for s, _ in collected]
        # 耗时把"等待用户点按钮"的时间扣掉
        start_time = snap.get("start_time", time.time()) + (time.time() - snap.get("paused_at", time.time()))
        model_calls = [snap.get("counters", {}).get("model", 0)]
        real_calls = [snap.get("counters", {}).get("real", 0)]
        emit("note", "人工审批完成，流程从暂停处继续。")
    else:
        # 全新运行
        # 有历史记录 -> 是聊天里的追问，问题直接用原话；
        # 没有历史 -> 全新研究任务，给话题套一层"研究"的说法（命令行 main.py 走这条路）
        if history is None:
            user_query = f"我想深入研究这个主题：{topic}"
        else:
            user_query = topic
        collected = []          # 已收集的 (步骤, 结果) 列表
        pending_steps = []      # planner 拆出来、还没执行的步骤
        rounds_used = 0         # 已执行的步数（受 MAX_STEPS 限制）
        review_cycles = 0       # reviewer 已审查的次数（受 MAX_REVIEW 限制）
        done_steps = []         # 已执行过的步骤名（给 replan 去重用）
        stats = {
            "rounds": 0,
            "tool_calls": [],
            "tool_call_count": 0,
            "elapsed_seconds": 0.0,
            "tokens_in": 0,
            "tokens_out": 0,
            "token_source": "estimated",
        }
        start_time = time.time()
        model_calls = [0]   # 模型调用总次数（列表包一层，函数里才能改）
        real_calls = [0]    # 其中 API 返回真实 usage 的次数

    if ask_approval is None:
        ask_approval = _cli_approval

    def acc(usage):
        """把一次模型调用的 token 用量累加进统计。"""
        stats["tokens_in"] += usage["in"]
        stats["tokens_out"] += usage["out"]
        model_calls[0] += 1
        if usage["real"]:
            real_calls[0] += 1

    # 编排状态：executor 暂停审批时会把整个 dict 快照带走（网页版 deepcopy）
    plan_state = {
        "user_query": user_query,
        "history": history,
        "collected": collected,
        "remaining_steps": pending_steps,
        "rounds_used": rounds_used,
        "review_cycles": review_cycles,
        "stats": stats,
        "start_time": start_time,
        "counters": {"model": model_calls[0], "real": real_calls[0]},
    }

    # ========== 节点 1：planner（规划） ==========
    if resume is None:
        emit("node", "🧩 planner｜正在把问题拆解成待办步骤……")
        steps, usage = planner(user_query, history)
        acc(usage)
        pending_steps = steps
        preview = "；".join(s[:40] for s in steps)
        emit("node", f"🧩 planner｜拆出 {len(steps)} 个步骤：{preview}")

    # ========== 节点 2 + 3：executor ↔ reviewer 循环 ==========
    while True:
        # ---- executor：把待办步骤逐步执行掉 ----
        while pending_steps and rounds_used < MAX_STEPS:
            step = pending_steps.pop(0)
            rounds_used += 1
            done_steps.append(step)
            stats["rounds"] = rounds_used
            emit("node", f"⚙️ executor｜执行第 {rounds_used} 步：{step[:50]}")

            # 快照最新的编排状态（审批暂停时 executor_step 会把它带走）
            plan_state.update({
                "current_step": step,
                "remaining_steps": list(pending_steps),
                "rounds_used": rounds_used,
                "review_cycles": review_cycles,
                "start_time": start_time,
                "counters": {"model": model_calls[0], "real": real_calls[0]},
            })

            observation, tool_name, usage = executor_step(
                step, user_query, collected, ask_approval, plan_state, emit
            )
            acc(usage)
            if tool_name:
                stats["tool_calls"].append(tool_name)  # 统计如实记录（失败/被拒也算调用）
            collected.append((step, observation))
            emit("observation", observation)

        # ---- 达到最大轮数：不再规划/审查，直接整理 ----
        if rounds_used >= MAX_STEPS:
            emit("note", f"已达到最大轮数上限（{MAX_STEPS} 步），进入最终整理。")
            break

        # ---- reviewer：审查信息是否充分 ----
        if review_cycles >= MAX_REVIEW:
            emit("note", f"已审查 {MAX_REVIEW} 次仍不充分，为避免打转，直接进入最终整理。")
            break

        emit("node", "🔍 reviewer｜正在检查信息是否充分……")
        verdict, suggestion, usage = reviewer(user_query, collected)
        acc(usage)
        review_cycles += 1
        if verdict == "enough":
            emit("node", "🔍 reviewer｜结论：信息足够，可以进入最终整理。")
            break
        emit("node", f"🔍 reviewer｜结论：信息不足，补充建议——{suggestion[:60]}")

        # ---- 回到 planner：按补充建议追加步骤 ----
        emit("node", "🧩 planner｜根据补充建议追加步骤……")
        new_steps, usage = planner(user_query, history, extra_hint=suggestion, done_steps=done_steps)
        acc(usage)
        pending_steps.extend(new_steps)
        emit("node", f"🧩 planner｜追加了 {len(new_steps)} 个步骤")
        if not pending_steps:
            emit("note", "规划节点没有追加出可用步骤，直接进入最终整理。")
            break

    # ========== 最终整理 ==========
    emit("node", "✍️ report｜汇总所有资料，生成最终报告……")
    final_messages = list(history) if history else []
    final_messages.append({
        "role": "user",
        "content": f"{user_query}\n\n【收集到的资料】\n{_fmt_collected(collected, per_item=800)}",
    })
    final_messages[-1]["content"] += "\n\n" + FINISH_PROMPT
    report, usage = call_model(final_messages, SYSTEM_REPORT)
    acc(usage)

    # ---------- 收尾：补齐统计并返回 ----------
    stats["rounds"] = rounds_used
    stats["tool_call_count"] = len(stats["tool_calls"])
    stats["elapsed_seconds"] = round(time.time() - start_time, 2)
    if model_calls[0] == 0:
        stats["token_source"] = "estimated"
    elif real_calls[0] == model_calls[0]:
        stats["token_source"] = "api"        # 每次调用都拿到了真实用量
    elif real_calls[0] == 0:
        stats["token_source"] = "estimated"  # 全靠估算
    else:
        stats["token_source"] = "mixed"      # 一部分真实、一部分估算
    return report, stats
