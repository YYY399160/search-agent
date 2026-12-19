"""
test_parse_retry.py —— 解析失败重试 + Thought 摘要流转的离线单元测试（零 API 消耗）

运行方式：python test_parse_retry.py

验证点：
    1. planner / executor / reviewer 输出格式解析失败时：
       先把格式错误反馈给模型，让它重写恰好 1 次（不会死循环）；
       重写仍失败才走安全兜底（单步骤 / 直接回答 / 默认足够）。
    2. executor 的 Thought 会提取成简短推理摘要，进入下一轮节点（reviewer）的输入，
       且摘要不在 <untrusted_data> 标签里（与外部不可信数据分开）。
"""

import agent


def check(name, condition, detail=""):
    print(f"  {'✅' if condition else '❌'} {name}" + ("" if condition else f"  | 实际：{detail}"))
    return bool(condition)


class SeqModel:
    """按顺序返回预设回复的假模型，记录每次收到的 messages。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []  # [messages 副本, ...]

    def __call__(self, messages, system):
        self.calls.append([dict(m) for m in messages])
        assert self.responses, "模型调用次数超出预设（可能死循环了）"
        return self.responses.pop(0), {"in": 10, "out": 5, "real": False}


class RoutedModel:
    """按 system 提示词路由到各自队列的假模型（给 run_agent 端到端用）。"""

    def __init__(self):
        self.log = []      # [(system, messages 副本), ...]
        self.queues = {}   # system -> [回复, ...]

    def set(self, system, responses):
        self.queues[system] = list(responses)

    def __call__(self, messages, system):
        self.log.append((system, [dict(m) for m in messages]))
        queue = self.queues[system]
        assert queue, f"出现未编排的模型调用（system 开头：{str(system)[:30]}……）"
        return queue.pop(0), {"in": 10, "out": 5, "real": False}


def with_model(model, fn):
    """临时替换 agent.call_model 跑 fn()，结束后还原。"""
    original = agent.call_model
    agent.call_model = model
    try:
        return fn()
    finally:
        agent.call_model = original


results = []
notes = []  # 收集 emit("note", ...) 的播报

# ---------- planner ----------
print("=== planner：解析失败 -> 反馈重写 1 次 ===")
notes.clear()
m = SeqModel(["我觉得直接搜索就行了，不需要列什么步骤清单。", "- 步骤甲\n- 步骤乙"])
steps, usages = with_model(m, lambda: agent.planner("测试问题", [], emit=lambda k, t: notes.append((k, t))))
results.append(check("重写后成功解析出步骤", steps == ["步骤甲", "步骤乙"], str(steps)))
results.append(check("总共恰好 2 次调用（失败 1 次 + 重写 1 次），不死循环", len(m.calls) == 2, len(m.calls)))
results.append(check("重写请求里带了格式反馈 + 原始输出（assistant 轮）",
                     "格式错误" in m.calls[1][-1]["content"] and m.calls[1][-2]["role"] == "assistant",
                     m.calls[1][-1]["content"][:60]))
results.append(check("token 用量按每次调用逐条返回（共 2 条）", len(usages) == 2, len(usages)))

print("=== planner：重写后仍失败 -> 安全兜底为单步骤 ===")
notes.clear()
m = SeqModel(["第一句随便说", "第二句还是随便说"])
steps, usages = with_model(m, lambda: agent.planner("测试问题", [], emit=lambda k, t: notes.append((k, t))))
results.append(check("兜底为单个步骤（不崩溃）", len(steps) == 1, str(steps)))
results.append(check("调用次数被限制在 2 次", len(m.calls) == 2, len(m.calls)))
results.append(check("播报里标注了'解析失败兜底'", any("兜底" in t for _, t in notes), str(notes)[:80]))

# ---------- executor ----------
print("=== executor：没有 Action 行 -> 反馈重写 1 次 ===")
m = SeqModel(["Thought: 只想了想，忘了输出 Action 这一行。",
              "Thought: 完成\nAction: finish\nAction Input: -"])
obs, tool, usages, thought = with_model(m, lambda: agent.executor_step(
    "测试步骤", "测试问题", [], [], "", lambda *a: True, {},
    emit=lambda k, t: notes.append((k, t))))
results.append(check("重写后正常返回（finish -> 直接回答）", tool is None and "完成" in obs, f"obs={obs[:60]}"))
results.append(check("总共恰好 2 次调用，不死循环", len(m.calls) == 2, len(m.calls)))
results.append(check("重写请求里带格式反馈", "格式错误" in m.calls[1][-1]["content"], m.calls[1][-1]["content"][:60]))

print("=== executor：重写后仍没有 Action -> 兜底为直接回答 ===")
notes.clear()
m = SeqModel(["只有一段话没有 Action。", "第二段还是没有 Action。"])
obs, tool, usages, thought = with_model(m, lambda: agent.executor_step(
    "测试步骤", "测试问题", [], [], "", lambda *a: True, {},
    emit=lambda k, t: notes.append((k, t))))
results.append(check("兜底为直接回答（不崩溃、不空跑工具）",
                     tool is None and isinstance(obs, str) and len(obs) > 0, f"obs={obs[:60]}"))
results.append(check("调用次数被限制在 2 次", len(m.calls) == 2, len(m.calls)))
results.append(check("播报里标注了'解析失败兜底'", any("兜底" in t for _, t in notes), str(notes)[:80]))

# ---------- reviewer ----------
print("=== reviewer：没有 VERDICT -> 反馈重写 1 次 ===")
m = SeqModel(["我觉得信息差不多够了。", "VERDICT: enough\nSUGGESTION: -"])
verdict, suggestion, usages = with_model(m, lambda: agent.reviewer("测试问题", [], emit=lambda k, t: notes.append((k, t))))
results.append(check("重写后解析出 enough", verdict == "enough", str(verdict)))
results.append(check("总共恰好 2 次调用，不死循环", len(m.calls) == 2, len(m.calls)))
results.append(check("重写请求里带格式反馈", "格式错误" in m.calls[1][-1]["content"], m.calls[1][-1]["content"][:60]))

print("=== reviewer：重写后仍没有 VERDICT -> 默认 enough 进入整理并标注 ===")
notes.clear()
m = SeqModel(["不用审查了吧。", "真的不用审查。"])
verdict, suggestion, usages = with_model(m, lambda: agent.reviewer("测试问题", [], emit=lambda k, t: notes.append((k, t))))
results.append(check("解析失败兜底：默认 enough", verdict == "enough", str(verdict)))
results.append(check("调用次数被限制在 2 次", len(m.calls) == 2, len(m.calls)))
results.append(check("播报里明确标注'解析失败兜底'", any("解析失败兜底" in t for _, t in notes), str(notes)[:80]))

# ---------- run_agent 端到端：Thought 摘要流转 ----------
print("=== run_agent 端到端：Thought 摘要进入下一轮节点输入 ===")
m = RoutedModel()
m.set(agent.PLANNER_PROMPT, ["- 搜索资料支撑回答"])
m.set(agent.EXECUTOR_PROMPT, ["Thought: 我需要搜索AI资料来支撑回答\nAction: finish\nAction Input: -"])
m.set(agent.REVIEWER_PROMPT, ["VERDICT: enough\nSUGGESTION: -"])
m.set(agent.SYSTEM_REPORT, ["# 报告"])
report, stats = with_model(m, lambda: agent.run_agent("测试问题", on_step=lambda *a: None))

executor_inputs = [msgs for sys_, msgs in m.log if sys_ is agent.EXECUTOR_PROMPT]
reviewer_inputs = [msgs for sys_, msgs in m.log if sys_ is agent.REVIEWER_PROMPT]
reviewer_content = "".join(msg["content"] for msg in reviewer_inputs[0])

results.append(check("统计里记录了最近几步的推理摘要",
                     stats.get("thought_summaries") == ["搜索资料支撑回答：我需要搜索AI资料来支撑回答"],
                     str(stats.get("thought_summaries"))[:100]))
results.append(check("executor 输入带【前序步骤的推理摘要】区段",
                     len(executor_inputs) == 1 and "前序步骤的推理摘要" in executor_inputs[0][0]["content"]))
results.append(check("reviewer 输入带推理摘要，摘要文本在其中",
                     "前序步骤的推理摘要" in reviewer_content and "搜索AI资料" in reviewer_content))
results.append(check("摘要在 <untrusted_data> 标签之外（与不可信数据分开）",
                     reviewer_content.rfind("</untrusted_data>") < reviewer_content.find("前序步骤的推理摘要")))

passed, total = sum(results), len(results)
print(f"\n共 {total} 项，通过 {passed} 项" + ("—— 全部通过 ✅" if passed == total else "—— 有失败 ❌"))
if passed != total:
    raise SystemExit(1)
