# 多步骤资料搜索整理助手

这是一个基于ReAct模式的AI Agent。无需复杂的框架，纯Python实现核心循环。

# 它能做什么？

当你输入一个主题，Agent会：

1.自主思考拆解搜索任务

2.调用DuckDuckGo搜索工具获取实时资料

3.根据搜索结果反思，决定是否继续搜索

4.最终将结果整理成结构化的Markdowm大纲和对比表格，并保存为'report.md'文件

# 技术栈

大模型大脑：智谱GLM-4（通过Anthropic SDK接入）

搜索工具：DuckDuckGo Search

核心逻辑：纯手写ReAct循环(Thought->Action->Observation)

# 如何运行？

1. 克隆仓库并安装依赖：

    `pip install anthropic duckduckgo-search python-dotenv`

3. 在根目录创建 `.env` 文件，填入你的 API Key：

   `ANTHROPIC_API_KEY=你的_API_Key`

5. 运行：

   `python main.py`
