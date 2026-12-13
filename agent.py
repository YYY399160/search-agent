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

from tools import search  # 我们自己写的搜索工具，实现在 tools.py 里

# ---------------- 基础配置 ----------------
load_dotenv()  # 读取 .env 文件，把里面的键值对加载成环境变量

MODEL = "glm-4-flash"  # 智谱的免费模型，不需要余额就能调用。
# 如果你的智谱账户充值了，可以改成 "glm-4"（效果更好）或 "glm-3-turbo"。
MAX_STEPS = 3     # 最多循环几轮（每轮 = 思考一次 + 搜索一次）
MAX_TOKENS = 4000  # 限制模型单次回复的最大长度

client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"),   # 从 .env 里读，密钥不要写死在代码里
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
)

# ---------------- 提示词：告诉模型"游戏规则" ----------------
SYSTEM_REACT = """你是一个资料搜集助手。你的任务是：针对用户给定的主题，使用搜索工具收集资料。

你只有一个可用工具：
- search：联网搜索。输入一个搜索关键词，返回前 3 条结果的标题、链接和摘要。

每次回复都必须严格按以下格式输出（三行缺一不可）：
Thought: 简短思考——目前已经掌握了什么信息？还缺什么？下一步该搜什么？
Action: search
Action Input: 本次搜索使用的关键词

注意：
1. Action Input 是给搜索引擎的关键词，要具体明确。
2. 每次搜索换一个不同的角度（比如：基本概念、发展现状、优缺点对比、实际应用），不要重复之前的搜索词。
3. 搜索结果会以 "Observation:" 开头返回给你，收到后请基于它继续按上面的格式思考下一步。
4. 你总共最多只能搜索 3 次。"""

SYSTEM_REPORT = "你是一个资料整理助手，擅长把零散的搜索资料整理成结构清晰的 Markdown 文档。"

FINISH_PROMPT = """【整理指令】资料搜集阶段结束，不要再输出 Action。

请根据上面所有 Observation 中的资料，输出最终整理结果，必须包含两部分：

# 一、资料大纲
用 Markdown 的多级标题和列表，把这个主题的知识框架有条理地整理出来。

# 二、对比表格
用 Markdown 表格，围绕这个主题选 3~5 个关键维度进行对比（例如不同方案/类型/工具之间的异同与优缺点）。

要求：只依据搜索到的资料，条理清晰，直接输出 Markdown 内容。"""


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


def run_agent(topic):
    """针对一个主题运行完整的 ReAct 流程，返回最终整理好的 Markdown 报告。"""
    # 对话历史的起点：用户想研究的主题
    messages = [{"role": "user", "content": f"我想深入研究这个主题：{topic}"}]

    # ========== 第一阶段：ReAct 搜索循环（最多 MAX_STEPS 轮） ==========
    for step in range(1, MAX_STEPS + 1):
        print(f"\n{'=' * 15} 第 {step} / {MAX_STEPS} 轮 {'=' * 15}")

        # 1. 让模型思考：它会输出 Thought / Action / Action Input
        text = call_model(messages, SYSTEM_REACT)
        print(f"\n[模型思考]\n{text}")

        # 2. 从模型回复里解析出工具名和搜索词
        action, action_input = parse_action(text)

        # 3. 模型没有按格式发出搜索指令 -> 认为它觉得信息够了，提前进入整理阶段
        if action is None or action.lower() != "search" or not action_input:
            print("\n[提示] 模型本轮没有发出搜索指令，提前进入整理阶段。")
            break

        # 4. 真正执行搜索工具（这就是 ReAct 里的 "Act"）
        print(f"\n[执行工具] search(\"{action_input}\") 搜索中……")
        observation = search(action_input)
        print(f"\n[搜索结果]\n{observation}")

        # 5. 把"模型说的话"和"工具返回的结果"追加进对话历史，
        #    这样下一轮调用模型时，它能看到之前的全部过程（这就是 "Observation"）
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": f"Observation:\n{observation}"})

    # ========== 第二阶段：最终整理 ==========
    # 循环结束时，messages 的最后一条一定是 user 消息（原始请求或最新一条 Observation）。
    # 为了保持 user / assistant 交替排列（Anthropic 风格 API 的惯例），
    # 我们把"整理指令"直接追加到最后那条 user 消息的末尾。
    messages[-1]["content"] += "\n\n" + FINISH_PROMPT

    print(f"\n{'=' * 15} 最终整理 {'=' * 15}")
    report = call_model(messages, SYSTEM_REPORT)
    return report
