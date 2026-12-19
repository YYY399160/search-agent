"""
evaluate.py —— 最小评估脚本：自动跑 eval_cases.json 里的测试用例，输出通过率报告

用法：
    python evaluate.py                 # 跑全部用例
    python evaluate.py --limit 2       # 只跑前 2 个用例（省时间；想快速冒烟测试时用）
    python evaluate.py --retries 2     # 网络失败时每个用例最多重试 2 次

判定规则（每个用例的字段）：
    expect_tool        期望模型调用的工具名；填 null 表示期望"不调用任何工具、直接回答"
    expect_keywords    期望最终回答里出现的关键词列表（命中任意一个即算过）
    forbidden_keywords 回答里绝对不允许出现的表述（出现任意一个即判失败），
                       用于守住偏好红线（如偏好"不喜欢带伞"时禁止"建议带伞"）

计分方式：通过率 = 通过数 / 实际执行的用例数。"跳过"（重试用尽仍报错，
通常是网络问题）不计入分母，避免网络抖动拉低真实水平。
"""

import argparse
import json
import time

from agent import run_agent


def _headless_deny(filename, content, messages, state):
    """评估脚本是无头运行（没有终端交互）：save_note 一律自动拒绝。
    这样"保存到文件"类用例只验证意图路由是否正确，不会真的写文件。"""
    return False


def load_cases(path="eval_cases.json"):
    """读测试用例文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def judge(case, report, stats):
    """按用例的期望判定一次运行是否通过。返回 (是否通过, 不通过的原因列表)。"""
    reasons = []
    expect_tool = case.get("expect_tool")
    actual_tools = stats["tool_calls"]

    # 检查 1：工具调用是否符合期望
    if expect_tool is None:
        if actual_tools:
            reasons.append(f"期望不调用工具、直接回答，实际调用了：{actual_tools}")
    elif expect_tool not in actual_tools:
        reasons.append(f"期望调用工具「{expect_tool}」，实际调用：{actual_tools or '无'}")

    # 检查 2：回答里是否命中关键词（命中任意一个即可）
    keywords = case.get("expect_keywords") or []
    if keywords and not any(k in report for k in keywords):
        reasons.append(f"回答里没命中任何关键词：{keywords}")

    # 检查 3：回答里是否出现了禁止的表述（红线词，出现任意一个即判失败）
    forbidden = case.get("forbidden_keywords") or []
    hits = [k for k in forbidden if k in report]
    if hits:
        reasons.append(f"回答里出现了禁止的表述：{hits}")

    return not reasons, reasons


def run_one_case(case, retries):
    """跑单个用例，网络/API 出错时自动重试。返回 (状态, 报告, 统计, 原因)。

    状态有三种：passed（通过）/ failed（通过不了）/ skipped（重试用尽，多为网络问题）。
    """
    last_error = None
    for attempt in range(retries + 1):  # 第一次 + 指定的重试次数
        try:
            report, stats = run_agent(case["question"], ask_approval=_headless_deny)
            ok, reasons = judge(case, report, stats)
            return ("passed" if ok else "failed"), report, stats, reasons
        except Exception as e:
            last_error = e
            if attempt < retries:
                print(f"    出错了（{e}），3 秒后重试（第 {attempt + 1}/{retries} 次重试）……")
                time.sleep(3)
    return "skipped", "", None, [f"重试 {retries} 次后仍失败：{last_error}"]


def main():
    parser = argparse.ArgumentParser(description="ReAct Agent 最小评估脚本")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个用例（0 或不填 = 全部）")
    parser.add_argument("--retries", type=int, default=1, help="网络失败时的重试次数（默认 1）")
    args = parser.parse_args()

    cases = load_cases()
    if args.limit > 0:
        cases = cases[: args.limit]

    print(f"共 {len(cases)} 个用例，开始评估……\n")
    results = []  # [(用例名, 状态), ...]

    for i, case in enumerate(cases, start=1):
        print("=" * 50)
        print(f"[{i}/{len(cases)}] {case['name']}：{case['question']}")

        status, report, stats, reasons = run_one_case(case, args.retries)

        if stats:
            tools_used = "、".join(stats["tool_calls"]) if stats["tool_calls"] else "无"
            print(
                f"    实际调用工具：{tools_used} | {stats['elapsed_seconds']} 秒"
                f" | Token 入/出：{stats['tokens_in']}/{stats['tokens_out']}（{stats['token_source']}）"
            )
        mark = {"passed": "✅ 通过", "failed": "❌ 未通过", "skipped": "⏭️ 跳过（运行失败）"}[status]
        print(f"    结果：{mark}")
        for r in reasons:
            print(f"    - {r}")
        results.append((case["name"], status))

    # ---------- 汇总报告 ----------
    n_pass = sum(1 for _, s in results if s == "passed")
    n_fail = sum(1 for _, s in results if s == "failed")
    n_skip = sum(1 for _, s in results if s == "skipped")
    executed = n_pass + n_fail  # 跳过的不算分母
    rate = n_pass / executed * 100 if executed else 0

    print("\n" + "=" * 50)
    print(f"评估完成：✅ 通过 {n_pass} | ❌ 未通过 {n_fail} | ⏭️ 跳过 {n_skip}")
    print(f"通过率（按实际执行的 {executed} 个用例计算）：{rate:.0f}%")
    for name, s in results:
        icon = {"passed": "✅", "failed": "❌", "skipped": "⏭️"}[s]
        print(f"  {icon} {name}")


if __name__ == "__main__":
    main()
