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
import re
import sqlite3
from datetime import datetime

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
            rounds              INTEGER NOT NULL,   -- executor 执行步数
            tool_calls          TEXT NOT NULL,      -- 工具名列表（JSON 数组字符串）
            tool_call_count     INTEGER NOT NULL,   -- 工具调用次数
            elapsed_seconds     REAL NOT NULL,      -- 耗时（秒）
            tokens_in           INTEGER NOT NULL,   -- 输入 token
            tokens_out          INTEGER NOT NULL,   -- 输出 token
            token_source        TEXT NOT NULL,      -- api / mixed / estimated
            estimated_cost_yuan REAL NOT NULL,      -- 估算成本（元）
            thought_summaries   TEXT NOT NULL DEFAULT '[]',  -- 最近几步的推理摘要（JSON）
            created_at          TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
        )
        """
    )
    # 兼容升级：更早版本的 run_stats 表没有 thought_summaries 列，自动补上。
    # 已有列时 ALTER 会报"duplicate column"，吞掉即可；旧记录该列取默认值 '[]'，仍可读。
    try:
        _run("ALTER TABLE run_stats ADD COLUMN thought_summaries TEXT NOT NULL DEFAULT '[]'")
    except sqlite3.OperationalError:
        pass
    _init_memory_tables()


# ---------- 长期记忆：跨会话事实/结论 + 用户稳定偏好 ----------

def _init_memory_tables():
    """建长期记忆两张表（已存在就跳过）。老库启动时自动补建，不影响旧表。"""
    _run(
        """
        CREATE TABLE IF NOT EXISTS memory_facts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            content    TEXT NOT NULL,              -- 记住的事实/结论（概括表述）
            category   TEXT NOT NULL DEFAULT 'fact',   -- fact（事实）/ preference（偏好）
            source     TEXT NOT NULL DEFAULT 'agent',  -- 来源：agent（自动提取）/ user（手动）
            created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
        )
        """
    )
    _run(
        """
        CREATE TABLE IF NOT EXISTS user_profile (
            key        TEXT PRIMARY KEY,           -- 偏好名（如"回答风格"），主键天然去重
            value      TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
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
             tokens_in, tokens_out, token_source, estimated_cost_yuan, thought_summaries)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            json.dumps(stats.get("thought_summaries", []), ensure_ascii=False),
        ),
    )


def load_last_run_stats():
    """读回最近一次运行的统计；数据库里一条都没有时返回 None。

    旧记录没有 thought_summaries 列值时按空列表处理，保证老数据可读。
    """
    _init_table()
    rows = _run(
        """
        SELECT rounds, tool_calls, tool_call_count, elapsed_seconds,
               tokens_in, tokens_out, token_source, estimated_cost_yuan, thought_summaries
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
        "thought_summaries": json.loads(r[8]) if r[8] else [],
    }


def clear_run_stats():
    """清空统计表（网页版"清空对话"按钮用）。"""
    _init_table()
    _run("DELETE FROM run_stats")


# ---------- 长期记忆的增删查（去重 + 相关性检索） ----------

def text_bigrams(text):
    """把文本转成字符 bigram 集合（最简单的相似度度量，不引入向量库）。

    例："北京天气" -> {"北京", "京天", "天气"}。空白去掉、统一小写。
    """
    text = re.sub(r"\s+", "", (text or "").lower())
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _normalize_memory(text):
    """记忆归一化（只用于去重/合并的比较，不改变存储的原文）：
    去掉空白、统一常见中英文标点、温度单位统一成"度"（15°C / 15摄氏度 -> 15度）、
    修正常见错字（如打字颠倒的"差出"->"出差"）。"""
    text = re.sub(r"\s+", "", text or "")
    table = str.maketrans({"，": ",", "。": ".", "、": ",", "！": "!", "？": "?", "：": ":"})
    text = text.translate(table)
    text = re.sub(r"(\d+)\s*℃", r"\1度", text)
    text = re.sub(r"(\d+)\s*°?\s*c", r"\1度", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s*摄氏度", r"\1度", text)
    return text.replace("差出", "出差")


def _memory_similar(new_norm, old_norm):
    """判断两条归一化记忆是否是"同一件事的不同措辞"（用于合并去重）。

    纯整体 bigram Jaccard 对"同一件事、不同表述"太迟钝（实测只有 0.2 左右，
    比如上面两条例子），所以改成：按标点把文本切成要点块，每一块在对方条目里
    找包含系数最高（|交集| / |较小集合|）的匹配块，>= 0.6 记为该块匹配；
    新条目里匹配上的块占比 >= 0.5 即判定相似（可合并）。
    """
    new_chunks = [c for c in re.split(r"[,.;；、()（）\n]", new_norm) if len(c) >= 2]
    old_chunks = [c for c in re.split(r"[,.;；、()（）\n]", old_norm) if len(c) >= 2]
    if not new_chunks or not old_chunks:
        return False
    matched = 0
    for new_chunk in new_chunks:
        g_new = text_bigrams(new_chunk)
        best = 0.0
        for old_chunk in old_chunks:
            g_old = text_bigrams(old_chunk)
            denom = min(len(g_new), len(g_old)) or 1
            best = max(best, len(g_new & g_old) / denom)
        if best >= 0.6:
            matched += 1
    return matched / len(new_chunks) >= 0.5


def add_memory_fact(content, category="fact", source="agent"):
    """新增一条事实/结论记忆。

    去重与合并规则（防止侧边栏出现碎片化重复项）：
    - 归一化后完全相同，或互为包含（意思被覆盖）-> 视为同一条：刷新时间，
      新内容更完整（更长）时把旧条目升级为新内容（合并）
    - 不同措辞但讲的是同一件事（分块相似，见 _memory_similar）-> 同样合并，不新增
    只有真正的新信息才插入新行并返回 True；去重/合并不新增，返回 False。
    """
    _init_memory_tables()
    content = (content or "").strip()
    if not content:
        return False
    content = content[:100]
    new_norm = _normalize_memory(content)
    rows = _run("SELECT id, content FROM memory_facts", fetch=True)
    for fact_id, existing in rows:
        old_norm = _normalize_memory(existing)
        if not old_norm or not new_norm:
            continue
        covered = new_norm in old_norm or old_norm in new_norm
        if old_norm == new_norm or covered or _memory_similar(new_norm, old_norm):
            # 同一条信息：刷新时间；新内容更完整时升级旧条目（合并，不新增碎片）
            _run(
                "UPDATE memory_facts SET content = ?, "
                "updated_at = datetime('now', 'localtime') WHERE id = ?",
                (content if len(new_norm) > len(old_norm) else existing, fact_id),
            )
            return False
    _run("INSERT INTO memory_facts (content, category, source) VALUES (?, ?, ?)",
         (content, category, source))
    return True


def list_memories(limit=100):
    """列出记忆，最新在前。返回 [{id, content, category, source, created_at, updated_at}, ...]"""
    _init_memory_tables()
    rows = _run(
        "SELECT id, content, category, source, created_at, updated_at "
        "FROM memory_facts ORDER BY id DESC LIMIT ?",
        (limit,),
        fetch=True,
    )
    return [
        {"id": r[0], "content": r[1], "category": r[2], "source": r[3],
         "created_at": r[4], "updated_at": r[5]}
        for r in rows
    ]


def delete_memory(fact_id):
    """按 id 删除一条记忆。"""
    _init_memory_tables()
    _run("DELETE FROM memory_facts WHERE id = ?", (fact_id,))


def clear_all_memories():
    """清空全部长期记忆（事实 + 偏好）。"""
    _init_memory_tables()
    _run("DELETE FROM memory_facts")
    _run("DELETE FROM user_profile")


# 这些是"元数据标签"而不是真正的偏好名——提取模型偶尔会把格式说明原样输出，必须拦截
_META_PROFILE_KEYS = ("记忆内容", "记忆内容类型", "内容类型", "记忆库", "记忆模块",
                      "记忆库使用", "记忆使用", "类型", "类别", "来源", "记录时间",
                      "时间", "使用", "使用频率", "调用次数",
                      "category", "source", "type", "meta", "metadata")
_META_PROFILE_VALUES = ("用户偏好", "偏好", "事实", "fact", "preference")


def upsert_user_profile(key, value):
    """写入/更新一条稳定偏好（key 重复即覆盖，天然去重）。

    key 或 value 是元数据标签（如 key=记忆内容类型、value=用户偏好）时拒绝写入，
    只保存真正可复用的偏好；成功返回 True，被拒/无效返回 False。
    """
    key = (key or "").strip()
    value = (value or "").strip()
    if not key or not value:
        return False
    if key.lower() in _META_PROFILE_KEYS or value.lower() in _META_PROFILE_VALUES \
            or key.lower() in _META_PROFILE_VALUES or value.lower() in _META_PROFILE_KEYS:
        return False
    _run(
        """
        INSERT INTO user_profile (key, value, updated_at)
        VALUES (?, ?, datetime('now', 'localtime'))
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = datetime('now', 'localtime')
        """,
        (key, value),
    )
    return True


def get_all_user_profile():
    """读全部稳定偏好，返回 [(key, value), ...]，按更新时间新→旧。"""
    _init_memory_tables()
    rows = _run("SELECT key, value FROM user_profile ORDER BY updated_at DESC", fetch=True)
    return [(r[0], r[1]) for r in rows]


def delete_user_profile(key):
    """按 key 删除一条稳定偏好。"""
    _init_memory_tables()
    _run("DELETE FROM user_profile WHERE key = ?", ((key or "").strip(),))


# 天气/出行类意图词：问题命中这些词时，偏好/画像类记忆无条件参与召回——
# 这类记忆的价值靠"意图"触发而不是字面重叠（"广州天气怎么样"和
# "出差怕冷不喜欢带伞"几乎没有共同字符，但出行建议恰恰需要这条记忆）
_INTENT_WORDS = ("天气", "气温", "温度", "预报", "出行", "穿衣", "穿什么", "带伞",
                 "雨具", "雨伞", "雨衣", "感冒", "怕冷", "旅游", "旅行", "出门")


def _is_profile_like(m):
    """偏好/画像类记忆：用户偏好，或描述用户自身情况的事实（怕冷、过敏、所在城市…）。"""
    return (m.get("category") == "preference"
            or any(w in m.get("content", "") for w in
                   ("偏好", "喜欢", "不喜欢", "怕", "过敏", "习惯", "用户")))


def find_relevant_memories(query, limit=5):
    """按当前问题检索长期记忆（供规划前注入上下文）。

    检索策略（两层）：
    1. 字面相关：字符 bigram 重叠（Jaccard）+ 时间新鲜度微调，从高到低排；
    2. 意图补充：问题命中天气/出行/穿衣/带伞等意图词时，无条件召回
       偏好/画像类记忆（含 user_profile 的偏好），保证出行建议能结合用户偏好。
    两层合并去重后返回最多 limit 条。
    """
    q = (query or "").strip()
    items = list_memories(limit=200)
    # user_profile 里的稳定偏好也是画像记忆，一并纳入召回
    for key, value in get_all_user_profile():
        items.append({"id": f"profile:{key}", "content": f"{key}：{value}",
                      "category": "preference", "created_at": ""})
    if not items or not q:
        return []

    intent_hit = any(w in q for w in _INTENT_WORDS)
    q_grams = text_bigrams(q)
    scored, seen = [], set()
    for m in items:
        if m["content"] in seen:
            continue
        seen.add(m["content"])
        m_grams = text_bigrams(m["content"])
        overlap = len(q_grams & m_grams)
        score = None
        if overlap:
            union = len(q_grams | m_grams) or 1
            score = overlap / union
            # 时间新鲜度微调（30 天半衰期近似）：越新略加分，只做微调
            try:
                created = datetime.strptime(m.get("created_at") or "", "%Y-%m-%d %H:%M:%S")
                age_days = max(0.0, (datetime.now() - created).total_seconds() / 86400)
            except ValueError:
                age_days = 0.0
            score += 0.1 / (1.0 + age_days / 30.0)
        elif intent_hit and _is_profile_like(m):
            score = 0.05  # 意图命中时的保底召回（排在任何字面相关记忆之后）
        if score is not None:
            scored.append((score, m))
    scored.sort(key=lambda x: -x[0])
    return [m for _, m in scored[:limit]]
