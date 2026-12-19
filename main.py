"""
main.py —— 程序入口：接收用户输入 -> 运行 Agent -> 打印并保存结果

运行方式：在命令行里执行  python main.py
"""

import sys

from agent import extract_memories, run_agent, should_extract_memory

# 安全措施：把打印输出的编码固定成 utf-8，遇到打不出的字符（比如天气里的 emoji 图标）
# 就替换掉而不是报错崩溃。不加这两行的话，Windows 中文终端（GBK 编码）可能直接崩掉。
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main():
    print("=" * 50)
    print("  ReAct 资料搜集整理 Agent")
    print("=" * 50)

    topic = input("\n请输入你想搜集资料的主题：").strip()
    if not topic:
        print("主题不能为空，程序结束。")
        return

    # 运行 Agent（中间的思考、搜索过程会实时打印出来）
    report, stats = run_agent(topic)

    # 打印最终报告
    print("\n" + "=" * 18 + " 最终报告 " + "=" * 18)
    print(report)

    # 顺手把报告保存成 Markdown 文件，方便用编辑器/预览工具查看
    filename = "report.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n>>> 报告已保存到 {filename}")

    # 打印本次运行统计（可观测性：跑得怎么样，一眼就能看到）
    tools_used = "、".join(stats["tool_calls"]) if stats["tool_calls"] else "无"
    print(
        f">>> 运行统计：{stats['rounds']} 轮 | 工具调用 {stats['tool_call_count']} 次（{tools_used}）"
        f" | 耗时 {stats['elapsed_seconds']} 秒"
        f" | Token 入/出：{stats['tokens_in']}/{stats['tokens_out']}（{stats['token_source']}）"
    )

    # 轻量记忆沉淀（有准入门槛：天气/出行等一次性查询沉淀 0 条，失败不影响主流程）
    try:
        if should_extract_memory(topic):
            n = extract_memories(topic, report)
            if n:
                print(f">>> 已沉淀 {n} 条长期记忆（跨会话可用，下次相关问题会自动召回）")
    except Exception:
        pass


if __name__ == "__main__":
    main()
