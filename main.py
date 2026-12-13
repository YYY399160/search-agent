"""
main.py —— 程序入口：接收用户输入 -> 运行 Agent -> 打印并保存结果

运行方式：在命令行里执行  python main.py
"""

from agent import run_agent


def main():
    print("=" * 50)
    print("  ReAct 资料搜集整理 Agent")
    print("=" * 50)

    topic = input("\n请输入你想搜集资料的主题：").strip()
    if not topic:
        print("主题不能为空，程序结束。")
        return

    # 运行 Agent（中间的思考、搜索过程会实时打印出来）
    report = run_agent(topic)

    # 打印最终报告
    print("\n" + "=" * 18 + " 最终报告 " + "=" * 18)
    print(report)

    # 顺手把报告保存成 Markdown 文件，方便用编辑器/预览工具查看
    filename = "report.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n>>> 报告已保存到 {filename}")


if __name__ == "__main__":
    main()
