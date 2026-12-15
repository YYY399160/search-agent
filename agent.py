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

import anthropic
from dotenv import load_dotenv

from tools import search, read_local_file, get_weather  # tools.py 里的三个工具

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
SYSTEM_REACT = """你是一个智能助手，可以使用三个工具来完成任务。请根据用户的问题自主判断该用哪个工具：

1. search —— 联网搜索。当需要查网上的资料、新闻、百科、最新信息时使用。
   Action Input 填搜索关键词，例如：人工智能 发展现状
2. read_local_file —— 读取本地文件。当用户问到某个本地文档（.txt / .md 等纯文本文件）的内容时使用。
   Action Input 填文件路径，例如：notes.md
3. get_weather —— 查询天气。当用户问某个城市/地区的天气时使用。
   Action Input 填城市名，例如：北京 或 Beijing

每次回复都必须严格按以下格式输出（三行缺一不可）：
Thought: 简短思考——用户的问题该用哪个工具？目前掌握了什么？还缺什么？
Action: 工具名（只能是 search、read_local_file、get_weather 之一）
Action Input: 该工具需要的参数（写法见上面每个工具的说明）

注意：
1. 一次只调用一个工具，参数必须写在 Action Input 这一行里。
2. 选工具的判断标准：查网上的资料用 search；问本地文档内容用 read_local_file；问天气用 get_weather。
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

def call_model(messages, system):
    """调用大模型，返回它输出的纯文本。

    messages 是对话历史列表，形如：
        [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    system 是系统提示词，相当于给模型立规矩，不参与对话历史。
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=messages,
    )
    # response.content 是内容块列表（可能有 text / thinking 等类型），
    # 这里只取出文本块并拼接成完整回复
    return "".join(block.text for block in response.content if block.type == "text")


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


def run_agent(topic, on_step=None, history=None):
    """针对一个主题运行完整的 ReAct 流程，返回最终整理好的 Markdown 报告。

    参数 on_step（可选）：一个"过程播报"函数。Agent 每走一步就调用它一次，
        调用方式是 on_step(kind, text)：
        kind 取值有 round（第几轮）/ thought（模型思考）/ tool（执行工具）/
        observation（工具结果）/ note（提示）。

    参数 history（可选）：之前的对话记录，格式形如：
        [{"role": "user", "content": "之前的问题"}, {"role": "assistant", "content": "之前的回答"}]
        网页聊天模式下把最近几轮问答传进来，模型就能看懂"追问"（比如先问北京天气，
        再问"那上海呢？"）。不传（默认 None）就当作全新任务。

    - on_step 不传：按老样子 print 到命令行，main.py 就是这种用法
    - on_step 传函数：过程交给它处理，app.py 网页版用它把每一步画到网页上
    这样 Agent 的核心逻辑只写一份，命令行和网页两种界面可以共用。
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

    # 有历史记录 -> 是聊天里的追问，问题直接用原话；
    # 没有历史 -> 全新研究任务，给话题套一层"研究"的说法（命令行 main.py 走这条路）
    if history is None:
        topic = f"我想深入研究这个主题：{topic}"

    # 注意 list(history) 是复制一份：Agent 中途往 messages 里追加内容时，
    # 不会改到调用方（app.py）存在 session_state 里的聊天记录
    messages = list(history) if history else []
    # 对话历史的起点 = 之前的聊天记录（如果有）+ 用户本次的新消息
    messages.append({"role": "user", "content": topic})

    # ========== 第一阶段：ReAct 循环（最多 MAX_STEPS 轮） ==========
    for step in range(1, MAX_STEPS + 1):
        emit("round", f"第 {step} / {MAX_STEPS} 轮")

        # 1. 让模型思考：它会输出 Thought / Action / Action Input
        text = call_model(messages, SYSTEM_REACT)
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

        # 4. 按工具名分发：模型选了哪个工具，就执行哪个（这就是 ReAct 里的 "Act"）
        emit("tool", f'{tool_name}("{action_input}") 执行中……')

        if tool_name == "search":
            observation = search(action_input)
        elif tool_name == "read_local_file":
            observation = read_local_file(action_input)
        elif tool_name == "get_weather":
            observation = get_weather(action_input)
        else:
            # 模型报了一个不存在的工具名 -> 把正确选项告诉它，下一轮它会自己纠正
            observation = (
                f"没有名为「{action}」的工具。"
                "可用工具只有：search（联网搜索）、read_local_file（读本地文件）、get_weather（查天气）。"
            )

        emit("observation", observation)

        # 5. 把"模型说的话"和"工具返回的结果"追加进对话历史，
        #    这样下一轮调用模型时，它能看到之前的全部过程（这就是 "Observation"）
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": f"Observation:\n{observation}"})

    # ========== 第二阶段：最终整理 ==========
    # 循环结束时，messages 的最后一条一定是 user 消息（原始请求或最新一条 Observation）。
    # 为了保持 user / assistant 交替排列（Anthropic 风格 API 的惯例），
    # 我们把"整理指令"直接追加到最后那条 user 消息的末尾。
    messages[-1]["content"] += "\n\n" + FINISH_PROMPT

    emit("round", "最终整理")
    report = call_model(messages, SYSTEM_REPORT)
    return report
