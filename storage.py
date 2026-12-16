"""
storage.py —— 会话持久化：用 Python 内置的 sqlite3 把网页聊天记录存进本地数据库

数据库文件是项目目录下的 chat_history.db，第一次用的时候会自动创建，
不需要手动安装任何东西（sqlite3 是 Python 自带的）。

网页版的用法：
    1. 每产生一条新消息（用户提问 / 助手回答），就调用 save_message 存进数据库
    2. 用户重新打开网页（session_state 是空的）时，调用 load_recent_messages(20)
       把最近 20 条记录从数据库里读回来，实现"重启后聊天记录还在"
"""

import json
import os
import sqlite3

# 数据库放在项目根目录（tools.py / storage.py 所在的文件夹），
# 这样不管从哪个路径启动程序，读写的都是同一个数据库文件
DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.db")


def _run(sql, params=(), fetch=False):
    """执行一条 SQL 语句：默认只执行，fetch=True 时额外返回查询结果。

    每次都新建连接 -> 执行 -> 提交 -> 关闭，简单又不会出现连接没关的问题。

    注意：必须先 conn.execute(...) 再按需 fetchall()。
    不能写成 `conn.execute(...).fetchall() if fetch else None`——
    Python 的三元表达式只会执行选中的那一支，fetch=False 时连 execute
    都不会跑，CREATE/INSERT 会静默失效（这是真实踩过的坑）。
    """
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.execute(sql, params)          # 1. 先执行 SQL
        rows = cursor.fetchall() if fetch else None  # 2. 需要结果时再取
        conn.commit()
        return rows
    finally:
        conn.close()


def _init_table():
    """建表（已存在就跳过）。两张表：聊天记录 + 运行统计。"""
    _run(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            role       TEXT NOT NULL,              -- 'user' 或 'assistant'
            content    TEXT NOT NULL,              -- 消息内容
            created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
        )
        """
    )
    _run(
        """
        CREATE TABLE IF NOT EXISTS run_stats (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            rounds              INTEGER NOT NULL,   -- ReAct 循环轮数
            tool_calls          TEXT NOT NULL,      -- 工具名列表（JSON 数组字符串）
            tool_call_count     INTEGER NOT NULL,   -- 工具调用次数
            elapsed_seconds     REAL NOT NULL,      -- 耗时（秒）
            tokens_in           INTEGER NOT NULL,   -- 输入 token
            tokens_out          INTEGER NOT NULL,   -- 输出 token
            token_source        TEXT NOT NULL,      -- api / mixed / estimated
            estimated_cost_yuan REAL NOT NULL,      -- 估算成本（元）
            created_at          TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
        )
        """
    )


def save_message(role, content):
    """往数据库里存一条聊天消息。"""
    _init_table()
    _run("INSERT INTO chat_messages (role, content) VALUES (?, ?)", (role, content))


def load_recent_messages(limit=20):
    """从数据库读回最近 limit 条消息，按时间从旧到新排列（网页显示的顺序）。

    SELECT 的 ORDER BY id DESC 先取最新的 limit 条，再 reversed 恢复正常顺序。
    """
    _init_table()
    rows = _run(
        "SELECT role, content FROM chat_messages ORDER BY id DESC LIMIT ?",
        (limit,),
        fetch=True,
    )
    return [{"role": role, "content": content} for role, content in reversed(rows)]


def pop_last_message():
    """删掉数据库里最后一条消息（Agent 运行出错、这条消息没有回答时用）。"""
    _init_table()
    _run("DELETE FROM chat_messages WHERE id = (SELECT MAX(id) FROM chat_messages)")


def clear_all():
    """清空整个聊天记录表（网页版"清空对话"按钮用）。"""
    _init_table()
    _run("DELETE FROM chat_messages")


# ---------- 运行统计的存取（可观测性） ----------

def save_run_stats(stats):
    """把一次运行的统计存进数据库。重启网页后统计面板靠它恢复。"""
    _init_table()
    _run(
        """
        INSERT INTO run_stats
            (rounds, tool_calls, tool_call_count, elapsed_seconds,
             tokens_in, tokens_out, token_source, estimated_cost_yuan)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            stats["rounds"],
            json.dumps(stats["tool_calls"], ensure_ascii=False),  # 列表转成 JSON 文本存储
            stats["tool_call_count"],
            stats["elapsed_seconds"],
            stats["tokens_in"],
            stats["tokens_out"],
            stats["token_source"],
            stats.get("estimated_cost_yuan", 0.0),
        ),
    )


def load_last_run_stats():
    """读回最近一次运行的统计；数据库里一条都没有时返回 None。"""
    _init_table()
    rows = _run(
        """
        SELECT rounds, tool_calls, tool_call_count, elapsed_seconds,
               tokens_in, tokens_out, token_source, estimated_cost_yuan
        FROM run_stats ORDER BY id DESC LIMIT 1
        """,
        fetch=True,
    )
    if not rows:
        return None
    r = rows[0]
    return {
        "rounds": r[0],
        "tool_calls": json.loads(r[1]),  # JSON 文本转回列表
        "tool_call_count": r[2],
        "elapsed_seconds": r[3],
        "tokens_in": r[4],
        "tokens_out": r[5],
        "token_source": r[6],
        "estimated_cost_yuan": r[7],
    }


def clear_run_stats():
    """清空统计表（网页版"清空对话"按钮用）。"""
    _init_table()
    _run("DELETE FROM run_stats")
