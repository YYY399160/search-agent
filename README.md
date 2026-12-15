# ReAct 智能助手

一个从零手写的 ReAct（Reasoning + Acting，推理 + 行动）Agent，不依赖 LangChain 等框架。
支持聊天式网页界面、会话持久化、文件读写安全白名单、高风险工具人工审批。

底层模型：智谱 glm-4-flash（免费）。代码结构刻意保持简单，适合学习 ReAct 原理。

## 功能一览

| 功能 | 说明 |
|---|---|
| 🔍 联网搜索 | DDG → 360 → Bing 三层回退，国内网络可用 |
| 📄 读本地文件 | 只允许读**项目目录内**的 `.txt` / `.md` 文件 |
| 🌤️ 查天气 | 调用免费接口 wttr.in，无需 API Key |
| 📝 保存笔记 | ⚠️ 高风险工具：写入前必须**人工批准**（网页点按钮 / 命令行按 y） |
| 💬 聊天界面 | Streamlit 实现，支持连续追问（自动携带最近两轮上下文） |
| 💾 会话持久化 | 聊天记录存进本地 `chat_history.db`（SQLite），重启网页自动恢复最近 20 条 |
| 🔐 文件安全 | 路径穿越（`../`）、绝对路径越界、`.env` 等隐藏文件一律拦截 |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置密钥：在项目目录创建 .env 文件，写入两行
#    ANTHROPIC_API_KEY=你的智谱API密钥
#    ANTHROPIC_BASE_URL=https://open.bigmodel.cn/api/paas/v4

# 3a. 启动网页版（推荐）
streamlit run app.py

# 3b. 或使用命令行版
python main.py
```

## 使用示例

- 「北京今天天气怎么样？」 → 自动选 `get_weather`
- 「帮我搜集一下人工智能的最新资讯」 → 自动选 `search`
- 「report.md 里写了什么？」 → 自动选 `read_local_file`
- 「把‘今天天气不错’保存成笔记」 → 自动选 `save_note` → 弹出审批卡片，批准后才写入

## 项目结构

```
├── main.py       命令行版入口
├── app.py        网页版入口（Streamlit 聊天界面）
├── agent.py      ReAct 核心循环：调用模型 / 解析 Action / 分发工具 / 人工审批
├── tools.py      四个工具的实现 + 文件读写安全白名单
├── storage.py    会话持久化（sqlite3）
├── requirements.txt
└── chat_history.db  运行后自动生成（聊天记录数据库）
```

## 安全设计

- **文件读写白名单**：`tools.py` 的 `_safe_project_path` 统一检查——只能在项目目录内、
  只能 `.txt` / `.md`、文件名以 `.` 开头的隐藏文件（如 `.env`）禁止访问。
- **高风险操作审批**：写文件（`save_note`）不会直接执行。命令行版在终端按 y/N 确认；
  网页版暂停 Agent 流程、弹出「批准执行 / 拒绝」卡片，选择结果作为 Observation
  返回给模型继续运行（见 `agent.py` 的 `ApprovalNeeded` 异常与 `resume` 模式）。
