# 多步骤资料搜索整理助手

这是一个基于ReAct模式的AI Agent。无需复杂的框架，纯Python实现核心循环。

# 它能做什么？

当你输入一个主题，Agent会自主判断调用哪个工具：

'search':联网搜索资料

'read_local_file':读取本地文件

'get_weather':查询城市天气

最终将搜集到的信息整理成结构化的Markdown大纲和对比表格，并保存为'report.md'


# 技术栈

大模型大脑：智谱GLM-4（通过Anthropic SDK接入）

搜索工具：DuckDuckGo Search

天气工具：wttr.in免费接口

网页界面：Streamlit

核心逻辑：纯手写ReAct循环(Thought->Action->Observation)

# 如何运行命令行版？

1. 克隆仓库并安装依赖：

    `pip install anthropic duckduckgo-search requests python-dotenv`

3. 在根目录创建 `.env` 文件，填入你的 API Key：

   `ANTHROPIC_API_KEY=你的_API_Key`

5. 运行：

   `python main.py`

#如何运行网页版？

1.安装Streamlit:

'pip install streamlit'

2.启动网页应用：

'streamlit run app.py'

3.浏览器打开'http://localhost:8501' 即可使用

