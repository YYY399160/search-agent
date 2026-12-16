# ReAct 智能助手

一个从零手写的轻量**多智能体**系统（planner → executor → reviewer 三节点编排），
不依赖 LangChain 等框架。执行节点内部沿用 ReAct（推理 + 行动）模式调用工具。
支持聊天式网页界面、会话持久化、文件读写安全白名单、高风险工具人工审批、运行统计与评估。

底层模型：智谱 glm-4-flash（免费）。代码结构刻意保持简单，适合学习 Agent 编排原理。

## 架构：三个节点

```
用户问题
   │
   ▼
┌─────────┐   拆成 1~3 个待办步骤
│ planner │──────────────────────┐
└─────────┘                      ▼
                        ┌─────────────┐   逐个步骤调用工具
                        │  executor   │   (search / read_local_file /
                        └─────────────┘    get_weather / save_note)
                                │ 已收集的信息
                                ▼
                        ┌─────────────┐  信息足够？──是──► 最终整理出报告
                        │  reviewer   │◄─否（带补充建议，最多审查 2 次）
                        └─────────────┘
                                │ 不足时回到 planner 追加步骤
```

- **planner**（规划节点）：把问题拆成 1~3 个可执行步骤；简单问题只拆出"直接回答"。
- **executor**（执行节点）：按步骤选工具并执行；步骤不需要工具时直接回答。
- **reviewer**（审查节点）：检查信息充分性，不足则给补充建议，交给 planner 追加步骤。

安全与限制继续生效：`MAX_STEPS=3` 步执行上限、`MAX_REVIEW=2` 次审查上限、
save_note 人工审批（网页弹卡片 / 命令行按 y）、文件读写白名单。

## 功能一览

| 功能 | 说明 |
|---|---|
| 🤖 多节点编排 | planner / executor / reviewer 三节点，网页实时显示当前节点 |
| 🔍 联网搜索 | DDG → 360 → Bing 三层回退，国内网络可用 |
| 📄 读本地文件 | 只允许读**项目目录内**的 `.txt` / `.md` 文件 |
| 🌤️ 查天气 | 调用免费接口 wttr.in，无需 API Key |
| 📝 保存笔记 | ⚠️ 高风险工具：写入前必须**人工批准**（网页点按钮 / 命令行按 y） |
| 💬 聊天界面 | Streamlit 实现，支持连续追问（自动携带最近两轮上下文） |
| 💾 会话持久化 | 聊天记录存进本地 `chat_history.db`（SQLite），重启网页自动恢复最近 20 条 |
| 🔐 文件安全 | 路径穿越（`../`）、绝对路径越界、`.env` 等隐藏文件一律拦截 |
| 📊 运行统计 | 每次运行的轮数 / 工具调用 / 耗时 / token 用量（API 真实值优先，缺了就估算） |
| 🧪 最小评估 | `evaluate.py` 自动跑测试用例并输出通过率报告 |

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
- 「把'今天天气不错'保存成笔记」 → 自动选 `save_note` → 弹出审批卡片，批准后才写入

## 运行统计（可观测性）

每次运行 Agent 都会收集一份统计：**总轮数、工具调用次数与名称、耗时（秒）、
输入/输出 token 数**。token 数优先使用 API 返回的真实 `usage`；API 没给就按
"2 字符 ≈ 1 token" 估算，并用 `token_source` 字段标明来源（`api` / `mixed` / `estimated`）。

- **命令行版**：每次运行结束自动打印一行统计。
- **网页版**：右侧边栏的「📊 最近一次运行」面板实时显示最近一次统计，
  并按名义单价（可在 `app.py` 顶部修改，glm-4-flash 实际免费）给出估算成本。

## 评估脚本（最小评估）

测试用例定义在 `eval_cases.json`，每个用例三个字段：
`question`（问题）、`expect_tool`（期望调用的工具，`null` 表示期望不调工具直接回答）、
`expect_keywords`（回答需命中的关键词，命中任意一个即可）。

```bash
python evaluate.py               # 跑全部 5 个用例（天气 / 读文件 / 搜索 / 权限拒绝 / 普通问答）
python evaluate.py --limit 2     # 只跑前 2 个用例（快速冒烟，省时间）
python evaluate.py --retries 2   # 网络/API 失败时每个用例重试 2 次
```

计分规则：**通过率 = 通过数 ÷ 实际执行的用例数**。运行出错（重试用尽仍失败，
通常是网络问题）的用例标记为"跳过"，不计入分母，避免网络抖动拉低真实水平。
用例是真实调用模型执行的，所以评估本身也会消耗 API 次数（glm-4-flash 免费）。

## 项目结构

```
├── main.py          命令行版入口（结束后打印运行统计）
├── app.py           网页版入口（聊天界面 + 节点可视化 + 审批卡片 + 统计面板）
├── agent.py         三节点编排：planner（规划）/ executor（执行）/ reviewer（审查）
│                    + run_agent（串联流程、审批暂停恢复、统计收集）
├── tools.py         四个工具的实现 + 文件读写安全白名单
├── storage.py       会话持久化（sqlite3：聊天记录 + 运行统计）
├── eval_cases.json  评估用例（问题 + 期望工具 + 期望关键词）
├── evaluate.py      评估脚本（通过率报告，支持 --limit / --retries）
├── requirements.txt
└── chat_history.db  运行后自动生成（聊天记录 + 运行统计数据库）
```

## 安全设计

- **文件读写白名单**：`tools.py` 的 `_safe_project_path` 统一检查——只能在项目目录内、
  只能 `.txt` / `.md`、文件名以 `.` 开头的隐藏文件（如 `.env`）禁止访问。
- **高风险操作审批**：写文件（`save_note`）不会直接执行。命令行版在终端按 y/N 确认；
  网页版暂停 Agent 流程、弹出「批准执行 / 拒绝」卡片，选择结果作为 Observation
  返回给模型继续运行（见 `agent.py` 的 `ApprovalNeeded` 异常与 `resume` 模式）。
