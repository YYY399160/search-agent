"""
tools.py —— 工具箱：Agent 的全部工具都在这里

目前有 3 个工具：
    1. search          —— 联网搜索（查资料用）
    2. read_local_file —— 读取本地文件（.txt / .md 等，问本地文档内容时用）
    3. get_weather     —— 查询天气（问某个城市的天气时用）

搜索策略（三层保险，谁先用谁，前面的失败自动换下一个）：
    第 1 层：ddgs 库（它就是 duckduckgo_search 改名后的新库）调 DuckDuckGo。
            按最初的要求优先用它；如果网络无法直连 DuckDuckGo（比如国内网络），
            这一步会超时失败，自动进入下一层。有代理的话可以把
            _search_ddg 里的 DDGS(timeout=8) 改成 DDGS(timeout=8, proxy="http://127.0.0.1:7890")。
    第 2 层：直接抓取 360 搜索（so.com）的结果页 —— 国内直连可用，中文结果相关度高。
    第 3 层：直接抓取 Bing（cn.bing.com）的结果页 —— 国内直连可用，
            但它对部分查询只会返回"按第一个词"的降级结果，所以放在最后一层。
"""

import base64  # 标准库：解码 Bing 跳转链接里藏着的真实网址
import html    # 标准库：还原网页里的 &amp; 这类 HTML 特殊字符
import re      # 标准库：正则表达式，用来从网页里提取搜索结果
import urllib.parse    # 标准库：给搜索词做 URL 编码
import urllib.request  # 标准库：发送 HTTP 请求

import requests  # 第三方库：更方便地发 HTTP 请求（get_weather 工具用它）

try:
    from ddgs import DDGS                 # 新名字（推荐安装这个）
except ImportError:
    from duckduckgo_search import DDGS    # 旧名字（兼容备用）

# 伪装成浏览器的 User-Agent：直接抓网页时必须带上，否则会被网站拒绝
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def _strip_tags(fragment):
    """把一段 HTML 文本清理成纯文本：去掉标签、去掉"阅读更多"、还原特殊字符。"""
    fragment = re.sub(r'<a[^>]*class="b_algoReadMore"[^>]*>.*?</a>', "", fragment, flags=re.S)
    text = re.sub(r"<[^>]+>", "", fragment)
    return html.unescape(text).strip()


def _fetch_page(url, timeout=10):
    """请求一个网页并返回它的 HTML 文本（带浏览器 User-Agent）。"""
    request = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    return urllib.request.urlopen(request, timeout=timeout).read().decode("utf-8", "ignore")


# ---------- 第 1 层：DuckDuckGo（通过 ddgs 库） ----------

def _search_ddg(query, max_results):
    """用 ddgs 库调 DuckDuckGo 搜索。

    返回统一格式的结果列表：[{"title":..., "snippet":..., "url":...}, ...]
    失败（比如网络不通、超时）时会抛异常，由上层 search() 捕获。
    """
    raw = DDGS(timeout=8).text(query, max_results=max_results, backend="duckduckgo")
    return [
        {
            "title": r.get("title", ""),
            "snippet": r.get("body", "") or r.get("description", ""),
            "url": r.get("href", "") or r.get("url", ""),
        }
        for r in raw
    ]


# ---------- 第 2 层：360 搜索 ----------

def _search_360(query, max_results):
    """直接抓取 360 搜索（so.com）的结果页并解析。

    360 结果页里每条结果是一个 <li class="res-list"> 块：
      标题在 <h3> 里的 <a> 标签上；真实网址藏在 a 标签的 data-mdurl 属性里
      （href 是 360 自己的跳转链接）；摘要在 class 含 res-list-summary 的 span 里。
    """
    params = urllib.parse.urlencode({"q": query, "rn": max_results})
    page = _fetch_page(f"https://www.so.com/s?{params}")

    results = []
    for block in re.findall(r'<li class="res-list".*?</li>', page, re.S):
        m = re.search(r'<h3[^>]*>\s*<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue  # 跳过 AI 问答卡片等没有标题链接的块
        # 真实网址在 data-mdurl 属性里，个别结果没有这个属性就退回跳转链接
        u = re.search(r'data-mdurl="([^"]+)"', block)
        link = html.unescape(u.group(1) if u else m.group(1))
        # 摘要可能没有，属于正常情况
        p = re.search(r'<span[^>]*class="[^"]*res-list-summary[^"]*"[^>]*>(.*?)</span>', block, re.S)
        snippet = _strip_tags(p.group(1)) if p else ""
        results.append({"title": _strip_tags(m.group(2)), "snippet": snippet, "url": link})
        if len(results) >= max_results:
            break

    if not results:
        raise RuntimeError("360 搜索页面里没有解析出结果（可能触发了人机验证）")
    return results


# ---------- 第 3 层：Bing ----------

def _unwrap_bing_link(link):
    """还原 Bing 的跳转链接。

    Bing 返回的结果链接有时长这样：
        https://www.bing.com/ck/a?...&u=a1aHR0cHM6Ly9vcGVuLmJpZ21vZGVsLmNuLw...
    其中 u 参数的值（去掉开头标记 a1 后）是真实网址的 base64 编码，
    解码后就是 https://open.bigmodel.cn/ 这种真实地址。
    """
    link = html.unescape(link)
    if "bing.com/ck/" not in link:
        return link
    m = re.search(r"[?&]u=a1([A-Za-z0-9_-]+)", link)
    if not m:
        return link
    encoded = m.group(1)
    encoded += "=" * (-len(encoded) % 4)  # base64 长度必须是 4 的倍数，不足就补 =
    try:
        real_url = base64.urlsafe_b64decode(encoded).decode("utf-8", "ignore")
        return real_url if real_url.startswith("http") else link
    except Exception:
        return link


def _search_bing(query, max_results):
    """直接抓取 Bing（cn.bing.com）的结果页并解析。

    注意 ensearch=1 是 Bing 的"国际版"开关，不加它的话，
    程序发出的请求只会得到按第一个词降级的结果。
    """
    params = urllib.parse.urlencode({"q": query, "count": max_results, "ensearch": "1"})
    page = _fetch_page(f"https://cn.bing.com/search?{params}")

    results = []
    for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        # 标题和链接在 <h2> 里的 <a> 标签上
        m = re.search(r'<h2[^>]*>\s*<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        link, title = _unwrap_bing_link(m.group(1)), _strip_tags(m.group(2))
        # 摘要在 <div class="b_caption"> 的 <p> 里（个别结果没有摘要，属正常）
        p = re.search(r'<div class="b_caption".*?<p[^>]*>(.*?)</p>', block, re.S)
        snippet = _strip_tags(p.group(1)) if p else ""
        results.append({"title": title, "snippet": snippet, "url": link})
        if len(results) >= max_results:
            break

    if not results:
        raise RuntimeError("Bing 页面里没有解析出结果（可能触发了人机验证）")
    return results


# ---------- 对外的主函数 ----------

def _format_results(results):
    """把统一格式的搜索结果整理成给模型看的文本。"""
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(f"{i}. 标题：{r['title']}\n   摘要：{r['snippet']}\n   链接：{r['url']}")
    return "\n\n".join(lines)


def search(query, max_results=3):
    """联网搜索工具（Agent 目前唯一的工具）。

    参数：
        query        搜索关键词（来自模型输出的 Action Input）
        max_results  返回结果条数，默认 3

    返回：
        一个字符串（标题 + 摘要 + 链接），会作为 Observation 交给模型阅读。
        注意：即使搜索失败也不抛异常，而是把错误信息当结果返回，
        这样 Agent 能"看到"搜索失败了，下一轮可以换个关键词重试。
    """
    # 依次尝试每个搜索方案，谁先用谁（想调换优先级，改这里的顺序即可）
    for func in (_search_ddg, _search_360, _search_bing):
        try:
            results = func(query, max_results)
        except Exception:
            continue  # 这个方案失败了（比如网络不通、超时），换下一个方案
        if results:
            return _format_results(results)
    return "搜索出错了：所有搜索方式都失败了，请换一个关键词再试。"


# ---------- 工具 2：读取本地文件 ----------

def read_local_file(filepath, max_chars=2000):
    """读取本地文件工具（.txt / .md 等纯文本文件）。

    参数：
        filepath   文件路径（来自模型输出的 Action Input）
        max_chars  最多返回前多少个字，默认 2000

    返回：
        文件内容的字符串。出错时（比如文件不存在）不抛异常，
        而是把错误说明当结果返回，这样模型能"看到"失败原因，下一轮可以纠正。
    """
    try:
        # 大多数文本文件都是 utf-8 编码，先按它读
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return f"读取失败：找不到文件「{filepath}」，请确认路径是否正确。"
    except UnicodeDecodeError:
        # 有些中文文件是 GBK 编码，按 utf-8 读会报错，这里换 GBK 再试一次
        try:
            with open(filepath, "r", encoding="gbk") as f:
                content = f.read()
        except Exception as e:
            return f"读取失败：文件打不开（{e}）"
    except Exception as e:
        return f"读取失败：{e}"

    if not content:
        return "（这个文件是空的）"
    return content[:max_chars]


# ---------- 工具 3：查询天气 ----------

def get_weather(city):
    """查询天气工具：调用免费天气服务 wttr.in（不需要 API Key）。

    参数：
        city  城市名（来自模型输出的 Action Input），比如 "北京" 或 "Beijing"

    返回：
        一行天气描述，形如 "Beijing: ☀️ +20°C"。
        出错时同样不抛异常，把错误说明当结果返回。
    """
    try:
        # 城市名要先做 URL 编码，中文城市名（比如"北京"）才能被网站正确识别
        city_encoded = urllib.parse.quote(city)
        # User-Agent 写成 curl：wttr.in 看到浏览器 UA 会返回一整页 HTML 网页，
        # 看到 curl 这种"命令行工具"的 UA，才返回我们想要的一行纯文本
        resp = requests.get(
            f"https://wttr.in/{city_encoded}?format=3",
            headers={"User-Agent": "curl"},
            timeout=10,
        )
        resp.raise_for_status()  # 状态码不是 200 就当请求失败处理
        resp.encoding = "utf-8"  # 明确用 utf-8 解码，防止天气图标和中文乱码
        return resp.text.strip()
    except Exception as e:
        return (
            f"天气查询失败：{e}（可能是网络问题，或者城市名不认识，"
            "可以试试改用英文/拼音城市名再查一次）"
        )
