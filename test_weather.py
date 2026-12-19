"""
test_weather.py —— 天气事实性回归测试（零真实 API 消耗，get_weather 用假数据替换）

运行方式：python test_weather.py

验证点：
    0. 天气描述中文化：Light drizzle->毛毛雨 等映射必须生效（lang_zh 假中文陷阱也有断言）
    1. 工具返回的明天温度原样进入报告（一致性），不出现编造值（如 -2°C）
    2. 工具失败时报告诚实说明"无法获取"，不编造任何数字
    3. 接口没有明天数据时报告诚实说"暂无可靠预报"
    4. 记忆里的旧温度不会被复制（以工具结果为准）
    5. evaluate 判定器的 forbidden_keywords 红线（偏好不喜欢带伞时禁"建议带伞"）

真实链路（真实模型 + 真实接口）由 evaluate.py 的
"广州明天天气（工具一致性）" 和 "查不到的城市（诚实回答）" 用例覆盖。
"""

import agent
from agent import run_agent
from tools import _wttr_desc


def _hour(desc, lang_value=None):
    """构造 wttr.in 风格的 hourly 片段（可选伪装的 lang_zh 字段）。"""
    h = {"weatherDesc": [{"value": desc}]}
    if lang_value is not None:
        h["lang_zh"] = [{"value": lang_value}]
    return h


def check(name, condition, detail=""):
    print(f"  {'✅' if condition else '❌'} {name}" + ("" if condition else f"  | 实际：{detail}"))
    return bool(condition)


class RoutedModel:
    """按 system 提示词路由到各自队列的假模型（给 run_agent 端到端用）。"""

    def __init__(self):
        self.log = []
        self.queues = {}

    def set(self, system, responses):
        self.queues[system] = list(responses)

    def __call__(self, messages, system):
        self.log.append((system, [dict(m) for m in messages]))
        queue = self.queues[system]
        assert queue, f"出现未编排的模型调用（system 开头：{str(system)[:30]}……）"
        return queue.pop(0), {"in": 10, "out": 5, "real": False}


def run_weather_scenario(fake_weather, executor_reply, report_reply):
    """跑一次天气查询流程：假 get_weather + 脚本化模型。返回 (报告, 统计, executor输入)。"""
    original = agent.call_model
    original_tool = agent.get_weather
    script = RoutedModel()
    script.set(agent.PLANNER_PROMPT, ["- get_weather：查询广州天气"])
    script.set(agent.EXECUTOR_PROMPT, [executor_reply])
    script.set(agent.REVIEWER_PROMPT, ["VERDICT: enough\nSUGGESTION: -"])
    script.set(agent.SYSTEM_REPORT, [report_reply])
    agent.call_model = script
    agent.get_weather = lambda city: fake_weather
    try:
        report, stats = run_agent("广州明天天气怎么样？", on_step=lambda *a: None)
        executor_input = "".join(msg["content"] for msg in script.log[1][1]) if len(script.log) > 1 else ""
        return report, stats, executor_input
    finally:
        agent.call_model, agent.get_weather = original, original_tool


FAKE_GZ = (
    "城市：广州（接口匹配地区：Shahe）\n"
    "当前实况：9°C，毛毛雨\n"
    "今天（2026-12-19）：8~15°C，小阵雨\n"
    "明天（2026-12-20）：6~12°C，多云"
)
FAKE_FAIL = "天气查询失败：连接超时（网络问题）"
FAKE_NO_TMR = (
    "城市：广州（接口匹配地区：Shahe）\n"
    "当前实况：9°C，多云\n"
    "今天（2026-12-19）：8~15°C，多云\n"
    "明天：暂无可靠的明天预报"
)

results = []

# ---------- 第 0 组：天气描述中文化（解析层映射，含 lang_zh 陷阱） ----------
print("=== 第 0 组：天气描述中文化映射 ===")
for en, want in [("Light drizzle", "毛毛雨"), ("Light rain shower", "小阵雨"),
                 ("Cloudy", "多云"), ("Sunny", "晴"), ("Overcast", "阴"),
                 ("Patchy rain nearby", "局部有雨"), ("Light rain", "小雨")]:
    got = _wttr_desc(_hour(en))
    results.append(check(f"{en} -> {want}", got == want, got))

results.append(check("陷阱：lang_zh 里装英文时仍走映射表（不信假中文）",
                     _wttr_desc(_hour("Light rain shower", lang_value="Light rain shower")) == "小阵雨",
                     _wttr_desc(_hour("Light rain shower", lang_value="Light rain shower"))))
results.append(check("lang_zh 真的是中文时优先采用",
                     _wttr_desc(_hour("Light rain", lang_value="小雨")) == "小雨",
                     _wttr_desc(_hour("Light rain", lang_value="小雨"))))

# ---------- 场景 1：工具数据一致流转 ----------
print("=== 场景 1：工具返回的明天温度必须原样进入报告（一致性） ===")
report, stats, executor_input = run_weather_scenario(
    FAKE_GZ,
    "Thought: 查询广州天气\nAction: get_weather\nAction Input: 广州",
    "# 广州天气\n明天（2026-12-20）：6~12°C，多云。",
)
results.append(check("路由到 get_weather", stats["tool_calls"] == ["get_weather"], str(stats["tool_calls"])))
results.append(check("报告包含工具返回的明天温度（6~12°C）", "6~12°C" in report, report[:80]))
results.append(check("报告包含工具返回的日期（2026-12-20）", "2026-12-20" in report, report[:80]))
results.append(check("报告没有编造的异常值（无 -2°C）", "-2°C" not in report))
results.append(check("工具失败信息没有混进成功场景", "天气查询失败" not in report))
results.append(check("报告里没有英文天气描述", "Light" not in report and "Cloudy" not in report))

# ---------- 场景 2：工具失败 -> 报告诚实说明，不编造数字 ----------
print("=== 场景 2：工具失败时诚实说明，不编造数字 ===")
report, stats, executor_input = run_weather_scenario(
    FAKE_FAIL,
    "Thought: 查询广州天气\nAction: get_weather\nAction Input: 广州",
    "# 广州天气\n无法获取广州天气：查询失败（网络超时），请稍后重试。",
)
results.append(check("失败场景：报告如实说明无法获取", "无法获取" in report, report[:80]))
results.append(check("失败场景：报告没有任何温度数字（不编造）", "°C" not in report, report[:80]))
results.append(check("失败场景：失败原因进入报告", "查询失败" in report, report[:80]))

# ---------- 场景 3：接口没有明天数据 -> 报告诚实说暂无 ----------
print("=== 场景 3：没有明天数据时报告诚实说明暂无 ===")
report, stats, executor_input = run_weather_scenario(
    FAKE_NO_TMR,
    "Thought: 查询广州天气\nAction: get_weather\nAction Input: 广州",
    "# 广州天气\n今天（2026-12-19）：8~15°C，多云。明天的预报暂无可靠数据。",
)
results.append(check("无明天数据：报告如实说暂无可靠预报", "暂无可靠" in report, report[:80]))
results.append(check("无明天数据：今天的真实数据仍然正常展示", "8~15°C" in report, report[:80]))
results.append(check("无明天数据：没有编造的明天温度", "明天（2026-12-20）" not in report))

# ---------- 场景 4：记忆上下文里的旧温度不会被复制 ----------
print("=== 场景 4：工具结果与旧上下文温度不同时，以工具结果为准 ===")
report, stats, executor_input = run_weather_scenario(
    FAKE_GZ,
    "Thought: 查询广州天气\nAction: get_weather\nAction Input: 广州",
    "# 广州天气\n明天（2026-12-20）：6~12°C，多云。（不是别的城市的温度）",
)
results.append(check("报告使用工具温度（6~12），不是 -2°C/-8°C 等旧数字",
                     "6~12°C" in report and "-2°C" not in report and "-8°C" not in report,
                     report[:80]))

# ---------- 场景 5：evaluate 判定器的禁词红线 ----------
print("=== 场景 5：evaluate 判定器的 forbidden_keywords 红线 ===")
from evaluate import judge

case = {"expect_tool": "get_weather",
        "expect_keywords": ["雨衣"],
        "forbidden_keywords": ["建议带伞", "个人舒适度"]}
stats_like = {"tool_calls": ["get_weather"]}
ok1, reasons1 = judge(case, "明天有点凉，注意个人舒适度，建议带伞出行。", stats_like)
results.append(check("判定器：出现禁词（建议带伞/个人舒适度）判失败",
                     ok1 is False and len(reasons1) >= 1, str(reasons1)))
ok2, reasons2 = judge(case, "您不喜欢带伞，建议改穿雨衣并注意保暖。", stats_like)
results.append(check("判定器：引用偏好+雨衣建议通过（'不喜欢带伞'的表述不算违规）",
                     ok2 is True, str(reasons2)))

passed, total = sum(results), len(results)
print(f"\n共 {total} 项，通过 {passed} 项" + ("—— 全部通过 ✅" if passed == total else "—— 有失败 ❌"))
if passed != total:
    raise SystemExit(1)
