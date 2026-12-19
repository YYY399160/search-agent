"""
test_missing_input.py —— 回归测试：模型输出 Action 但缺失/为空 Action Input 时，
Agent 必须优雅返回错误 Observation，而不是抛 TypeError 崩溃或空跑工具。

运行方式：python test_missing_input.py
（本测试用"假模型"模拟输出，不消耗真实 API 调用）

模拟的模型输出形如：
    Thought: 需要读取文件。
    Action: read_local_file
    （注意：没有 Action Input 这一行 —— 这就是曾导致真实崩溃的输出）
"""

import agent
from agent import executor_step
from tools import read_local_file, save_note, get_weather, search, _safe_project_path


def run_executor_with(fake_model_text):
    """把 agent.call_model 临时换成"假模型"（固定返回 fake_model_text），跑一次 executor_step。

    返回 executor_step 的 (观察结果, 工具名, token用量)；结束时还原真函数。
    """
    def fake(messages, system):
        return fake_model_text, {"in": 10, "out": 5, "real": False}

    original = agent.call_model
    agent.call_model = fake
    try:
        return executor_step(
            "测试步骤",              # 当前步骤
            "测试问题",              # 用户原始问题
            [],                      # 已收集信息
            [],                      # 前序步骤的推理摘要
            "",                      # 召回的长期记忆（本测试不涉及）
            lambda *args: True,      # 审批函数（格式错误时根本走不到这里）
            {},                      # 编排状态
        )
    finally:
        agent.call_model = original  # 还原，避免影响后续测试


def check(name, condition, detail=""):
    """打印一项测试结果，返回是否通过。"""
    print(f"  {'✅' if condition else '❌'} {name}" + ("" if condition else f"  | 实际：{detail}"))
    return bool(condition)


results = []

print("=== 第 1 组：executor_step 层——模型输出 Action 但缺 Action Input ===")
obs, tool, usages, thought = run_executor_with("Thought: 读文件\nAction: read_local_file\n")
results.append(check(
    "read_local_file 缺参数 -> 错误 Observation，不抛 TypeError",
    isinstance(obs, str) and "缺少 Action Input" in obs and tool == "read_local_file",
    f"obs={obs[:80]}",
))

obs, tool, usages, thought = run_executor_with("Thought: 存笔记\nAction: save_note\n")
results.append(check(
    "save_note 缺参数 -> 错误 Observation，不抛 TypeError",
    isinstance(obs, str) and "缺少 Action Input" in obs and tool == "save_note",
    f"obs={obs[:80]}",
))

obs, tool, usages, thought = run_executor_with("Thought: 查天气\nAction: get_weather\nAction Input:   \n")
results.append(check(
    "get_weather 参数只有空格 -> 同样拦截",
    isinstance(obs, str) and "缺少 Action Input" in obs,
    f"obs={obs[:80]}",
))

obs, tool, usages, thought = run_executor_with("Thought: 搜资料\nAction: search\nAction Input:\n")
results.append(check(
    "search 参数为空（只有冒号） -> 同样拦截",
    isinstance(obs, str) and "缺少 Action Input" in obs,
    f"obs={obs[:80]}",
))

obs, tool, usages, thought = run_executor_with(
    "Thought: 存笔记\nAction: save_note\nAction Input: 只有内容没有竖线分隔符\n"
)
results.append(check(
    "save_note 缺 | 分隔符 -> 格式错误提示（原有行为保持）",
    isinstance(obs, str) and "参数格式不对" in obs,
    f"obs={obs[:80]}",
))

print("=== 第 2 组：tools 层——None / 空字符串直接传入工具 ===")
r = read_local_file(None)
results.append(check("read_local_file(None) -> 错误字符串（无 TypeError）",
                     isinstance(r, str) and "读取失败" in r, str(r)[:80]))
r = read_local_file("   ")
results.append(check("read_local_file('   ') -> 错误字符串",
                     isinstance(r, str) and "读取失败" in r, str(r)[:80]))
r = save_note(None, "内容")
results.append(check("save_note(None, ...) -> 错误字符串",
                     isinstance(r, str) and "保存失败" in r, str(r)[:80]))
r = save_note("a.md", "")
results.append(check("save_note('a.md', '') -> 错误字符串",
                     isinstance(r, str) and "保存失败" in r, str(r)[:80]))
r = save_note("a.md", None)
results.append(check("save_note('a.md', None) -> 错误字符串",
                     isinstance(r, str) and "保存失败" in r, str(r)[:80]))
r = get_weather(None)
results.append(check("get_weather(None) -> 错误字符串",
                     isinstance(r, str) and "天气查询失败" in r, str(r)[:80]))
r = search("")
results.append(check("search('') -> 错误字符串",
                     isinstance(r, str) and "搜索出错了" in r, str(r)[:80]))
path, err = _safe_project_path(None, (".txt", ".md"))
results.append(check("_safe_project_path(None) -> 返回错误（无 TypeError）",
                     path is None and isinstance(err, str) and err, str(err)[:80]))

passed = sum(results)
total = len(results)
print(f"\n共 {total} 项，通过 {passed} 项" + ("—— 全部通过 ✅" if passed == total else "—— 有失败 ❌"))
if passed != total:
    raise SystemExit(1)
