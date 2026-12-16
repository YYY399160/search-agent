"""
agent.py —— 核心循环：手写 ReAct（Reasoning + Acting，推理 + 行动）

ReAct 的工作方式一句话就能说清：
    模型思考要做什么（Thought）
    -> 决定调用什么工具、传什么参数（Action / Action Input）
    -> 程序真正去执行工具
    -> 把工具返回的结果作为"观察"（Observation）喂回给模型
    -> 模型基于新信息继续思考……如此循环，直到资料够了再输出最终答案

这个文件只做三件事：
    1. call_model()   ：调用大模型
    2. parse_action() ：从模型回复的文本里解析出工具名和参数
    3. run_agent()    ：把上面两步串成循环
"""

import os
import time  # 标准库：计时（统计每次运行耗时用）

import anthropic
from dotenv import load_dotenv

from tools import search, read_local_file, get_weather, save_note  # tools.py 里的四个工具

# ---------------- 基础配置 ----------------
load_dotenv()  # 读取 .env 文件，把里面的键值对加载成环境变量

MODEL = "glm-4-flash"  # 智谱的免费模型，不需要余额就能调用。
# 如果你的智谱账户充值了，可以改成 "glm-4"（效果更好）或 "glm-3-turbo"。
MAX_STEPS = 3     # 最多循环几轮（每轮 = 思考一次 + 调用一次工具）
MAX_TOKENS = 4000  # 限制模型单次回复的最大长度

client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"),   # 从 .env 里读，密钥不要写死在代码里
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
)

# ---------------- 提示词：告诉模型"游戏规则" ----------------
SYSTEM_REACT = """你是一个智能助手，可以使用四个工具来完成任务。请根据用户的问题自主判断该用哪个工具：

1. search —— 联网搜索。当需要查网上的资料、新闻、百科、最新信息时使用。
   Action Input 填搜索关键词，例如：人工智能 发展现状
2. read_local_file —— 读取本地文件。当用户问到某个本地文档（.txt / .md 等纯文本文件）的内容时使用。
   只允许读取项目目录内的 .txt / .md 文件，其他路径会被安全机制拒绝。
   Action Input 填文件路径，例如：notes.md
3. get_weather —— 查询天气。当用户问某个城市/地区的天气时使用。
   Action Input 填城市名，例如：北京 或 Beijing
4. save_note —— 保存笔记。当用户让你把某段内容记录、保存成文件时使用。这是高风险操作，
   写入前需要人工批准；如果被拒绝，不要反复重试。
   Action Input 格式：文件名 | 内容（写在一行里，内容中换行的地方用 \\n 两个字符代替）
   例如：读书笔记.md | ReAct 要点\\n1. 先思考\\n2. 再行动

每次回复都必须严格按以下格式输出（三行缺一不可）：
Thought: 简短思考——用户的问题该用哪个工具？目前掌握了什么？还缺什么？
Action: 工具名（只能是 search、read_local_file、get_weather、save_note 之一）
Action Input: 该工具需要的参数（写法见上面每个工具的说明）

注意：
1. 一次只调用一个工具，参数必须写在 Action Input 这一行里。
2. 选工具的判断标准：查网上的资料用 search；问本地文档内容用 read_local_file；
   问天气用 get_weather；要保存笔记文件用 save_note。
3. 工具结果会以 "Observation:" 开头返回给你，收到后请基于它继续按上面的格式思考下一步。
4. 你总共最多只能调用 3 次工具。
5. 当你判断信息已经足够、不再需要任何工具时，输出：Action: finish（Action Input 填 -）。"""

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


# ---------------- 三个核心函数 ----------------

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

    解析不到就返回 (None, None)，调用方据此判断模型是否不再想搜索了。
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


class ApprovalNeeded(Exception):
    """网页版专用异常：模型想执行高风险工具（写文件），流程需要暂停，
    等用户在网页上点「批准执行 / 拒绝」。异常对象里带着恢复流程所需的全部信息。

    用"异常"来传达暂停信号是刻意的：这样 run_agent 的循环代码完全不用关心
    网页交互的细节，谁调用它谁负责接住这个异常、展示审批界面、再决定怎么继续。
    """

    def __init__(self, messages, filename, content):
        self.messages = messages      # 暂停那一刻的对话记录（恢复时要接着用）
        self.filename = filename      # 模型想写入的文件名
        self.content = content        # 模型想写入的内容
        super().__init__(f"等待人工审批：模型请求写入文件「{filename}」")


def _cli_approval(filename, content, messages):
    """命令行版的人工审批：在终端里打印待写入内容，让用户按 y / 其他键决定。

    参数 messages 是统一签名要求的（见 run_agent 里 ask_approval 的调用处），
    命令行版用不到它，所以这里不使用。
    """
    print(f"\n[需要人工审批] 模型想把下面的内容写入文件「{filename}」：")
    print("-" * 40)
    print(content[:800] + ("……（内容过长已截断显示）" if len(content) > 800 else ""))
    print("-" * 40)
    answer = input("批准写入吗？输入 y 批准，其他任意内容拒绝：").strip().lower()
    return answer == "y"


def run_agent(topic=None, on_step=None, history=None, ask_approval=None, resume=None):
    """针对一个主题运行完整的 ReAct 流程，返回最终整理好的 Markdown 报告。

    参数 on_step（可选）：一个"过程播报"函数。Agent 每走一步就调用它一次，
        调用方式是 on_step(kind, text)：
        kind 取值有 round（第几轮）/ thought（模型思考）/ tool（执行工具）/
        observation（工具结果）/ note（提示）。

    参数 history（可选）：之前的对话记录，格式形如：
        [{"role": "user", "content": "之前的问题"}, {"role": "assistant", "content": "之前的回答"}]
        网页聊天模式下把最近几轮问答传进来，模型就能看懂"追问"（比如先问北京天气，
        再问"那上海呢？"）。不传（默认 None）就当作全新任务。

    参数 ask_approval（可选）：高风险工具（save_note 写文件）的人工审批函数，
        调用方式 ask_approval(filename, content, messages)，返回 True=批准 False=拒绝。
        不传（默认 None）就用命令行终端确认（_cli_approval）。
        网页版传进来的是一个"抛出 ApprovalNeeded 异常"的函数，让流程暂停等用户点按钮。

    参数 resume（可选）：恢复模式。网页版审批结束后，从这里继续跑：
        resume = {"messages": 暂停时的对话记录, "observation": 审批结果文字}
        Agent 会把审批结果当作 Observation 接回对话，继续后面的循环。

    - on_step 不传：按老样子 print 到命令行，main.py 就是这种用法
    - on_step 传函数：过程交给它处理，app.py 网页版用它把每一步画到网页上
    这样 Agent 的核心逻辑只写一份，命令行和网页两种界面可以共用。

    返回值：(最终报告, 运行统计) 元组。统计 stats 形如：
        {
            "rounds": 2,                          # ReAct 循环跑了几轮（模型思考几次）
            "tool_calls": ["get_weather"],        # 依次调用的工具名（含调用失败/被拒的）
            "tool_call_count": 1,                 # 工具调用总次数
            "elapsed_seconds": 5.32,              # 整个运行耗时（秒）
            "tokens_in": 1234, "tokens_out": 567, # 输入/输出 token 数
            "token_source": "api",                # api=真实统计 / estimated=估算 / mixed=混合
        }
    """

    def emit(kind, text):
        """把一步过程发出去：传了回调就走回调（网页版），没传就 print（命令行版）。"""
        if on_step is None:
            if kind == "round":
                print(f"\n{'=' * 15} {text} {'=' * 15}")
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

    # ---------- 运行统计（可观测性）----------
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
    model_calls = [0]   # 模型调用总次数（用列表包一层，函数里才能改）
    real_calls = [0]    # 其中 API 返回了真实 usage 的次数

    def acc(usage):
        """把一次模型调用的 token 用量累加进统计。"""
        stats["tokens_in"] += usage["in"]
        stats["tokens_out"] += usage["out"]
        model_calls[0] += 1
        if usage["real"]:
            real_calls[0] += 1

    # ---- 对话历史的准备：两种启动方式 ----
    if resume is not None:
        # 恢复模式：人工审批后接着跑。把审批结果当作 Observation 接回对话，
        # 然后直接进入循环——循环第一轮就会让模型基于这条 Observation 继续思考
        messages = list(resume["messages"])
        messages.append({"role": "user", "content": f"Observation:\n{resume['observation']}"})
    else:
        # 全新/追问模式
        # 有历史记录 -> 是聊天里的追问，问题直接用原话；
        # 没有历史 -> 全新研究任务，给话题套一层"研究"的说法（命令行 main.py 走这条路）
        if history is None:
            topic = f"我想深入研究这个主题：{topic}"

        # 注意 list(history) 是复制一份：Agent 中途往 messages 里追加内容时，
        # 不会改到调用方（app.py）存在 session_state 里的聊天记录
        messages = list(history) if history else []
        # 对话历史的起点 = 之前的聊天记录（如果有）+ 用户本次的新消息
        messages.append({"role": "user", "content": topic})

    # 没有指定审批函数 -> 命令行模式：在终端里问用户"批不批准"
    if ask_approval is None:
        ask_approval = _cli_approval

    # ========== 第一阶段：ReAct 循环（最多 MAX_STEPS 轮） ==========
    for step in range(1, MAX_STEPS + 1):
        emit("round", f"第 {step} / {MAX_STEPS} 轮")
        stats["rounds"] += 1

        # 1. 让模型思考：它会输出 Thought / Action / Action Input
        text, usage = call_model(messages, SYSTEM_REACT)
        acc(usage)
        emit("thought", text)

        # 2. 从模型回复里解析出工具名和搜索词
        action, action_input = parse_action(text)

        # 3. 模型没有按格式发出工具指令 -> 认为它觉得信息够了，提前进入整理阶段
        if action is None:
            emit("note", "模型本轮没有发出工具指令，提前进入整理阶段。")
            break

        # 工具名统一转成小写再比较，防止模型写出 "Search"、"GET_WEATHER" 这种大小写不一样的写法
        tool_name = action.strip().lower()

        # glm-4-flash 这类小模型表达"我做完了"的方式五花八门（null / None / 无 / finish……），
        # 全部归为一类：当作"信息够了"，提前进入整理阶段
        if tool_name in ("", "null", "none", "无", "finish", "done", "结束", "完成") or not action_input:
            emit("note", "模型认为信息已经够了，提前进入整理阶段。")
            break

        # 4. 先把"模型说的话"记进对话历史，再执行工具。
        #    顺序很重要：如果执行工具时触发人工审批暂停，恢复时的上下文才是完整的
        #    （模型说了什么 + Observation 是什么，都接得上）
        messages.append({"role": "assistant", "content": text})

        # 5. 按工具名分发：模型选了哪个工具，就执行哪个（这就是 ReAct 里的 "Act"）
        stats["tool_calls"].append(tool_name)  # 记进统计（即使后面执行失败/被拒也如实记录）
        emit("tool", f'{tool_name}("{action_input}") 执行中……')

        if tool_name == "search":
            observation = search(action_input)
        elif tool_name == "read_local_file":
            observation = read_local_file(action_input)
        elif tool_name == "get_weather":
            observation = get_weather(action_input)
        elif tool_name == "save_note":
            # 高风险工具：写入前必须人工批准（网页版在这里暂停等用户点按钮，
            # 命令行版在终端里问一次 y/n）。审批函数返回 False 就把拒绝当 Observation
            # Action Input 的约定格式：文件名 | 内容（写在一行，换行处用字符 \n 代替）
            if "|" not in action_input:
                observation = (
                    "save_note 的参数格式不对。正确格式：文件名 | 内容"
                    "（用竖线 | 分隔，内容里的换行用 \\n 两个字符代替），请修正后重试。"
                )
            else:
                filename, note_content = action_input.split("|", 1)
                filename = filename.strip()
                note_content = note_content.strip().replace("\\n", "\n")
                if not note_content:
                    observation = "save_note 失败：笔记内容是空的，请提供要保存的内容。"
                elif not ask_approval(filename, note_content, messages):
                    observation = "用户拒绝了这个写入操作。不要再尝试写入，基于已有资料完成任务即可。"
                else:
                    observation = save_note(filename, note_content)
        else:
            # 模型报了一个不存在的工具名 -> 把正确选项告诉它，下一轮它会自己纠正
            observation = (
                f"没有名为「{action}」的工具。"
                "可用工具只有：search（联网搜索）、read_local_file（读本地文件）、"
                "get_weather（查天气）、save_note（保存笔记）。"
            )

        emit("observation", observation)

        # 6. 把"工具返回的结果"追加进对话历史，
        #    这样下一轮调用模型时，它能看到之前的全部过程（这就是 "Observation"）
        messages.append({"role": "user", "content": f"Observation:\n{observation}"})

    # ========== 第二阶段：最终整理 ==========
    # 循环结束时，messages 的最后一条一定是 user 消息（原始请求或最新一条 Observation）。
    # 为了保持 user / assistant 交替排列（Anthropic 风格 API 的惯例），
    # 我们把"整理指令"直接追加到最后那条 user 消息的末尾。
    messages[-1]["content"] += "\n\n" + FINISH_PROMPT

    emit("round", "最终整理")
    report, usage = call_model(messages, SYSTEM_REPORT)
    acc(usage)

    # ---------- 收尾：补齐统计并返回 ----------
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
