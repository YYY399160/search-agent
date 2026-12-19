"""
tools.py —— 工具箱：Agent 的全部工具都在这里

目前有 5 个工具：
    1. search          —— 联网搜索（查资料用）
    2. read_local_file —— 读取本地文件（.txt / .md 等，问本地文档内容时用）
    3. get_weather     —— 查询天气（问某个城市的天气时用）
    4. save_note       —— 保存笔记到本地【文件】（高风险：会写硬盘，调用前必须人工批准）
    5. save_memory     —— 记住信息到【长期记忆库】（低风险：只写本地数据库，无需审批）

意图路由（两句口诀）：
    用户说"记住 / 记一下 / 以后请记得"      -> save_memory（不碰文件）
    用户说"保存成文件 / 写入 xxx / 存成笔记" -> save_note（要人工审批）

安全规则（read_local_file 和 save_note 都遵守）：
    只允许访问「项目目录及其子目录」下的 .txt / .md 文件；
    ../ 路径穿越、绝对路径乱指、.env 等隐藏/敏感文件，一律拒绝并返回明确错误。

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
import os      # 标准库：路径拼接、判断文件是否存在（文件读写工具用它做安全检查）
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
    # 参数防御：关键词为空时直接报错，不浪费三次网络请求
    if not isinstance(query, str) or not query.strip():
        return "搜索出错了：搜索关键词为空，请提供关键词后再试。"

    # 依次尝试每个搜索方案，谁先用谁（想调换优先级，改这里的顺序即可）
    for func in (_search_ddg, _search_360, _search_bing):
        try:
            results = func(query, max_results)
        except Exception:
            continue  # 这个方案失败了（比如网络不通、超时），换下一个方案
        if results:
            return _format_results(results)
    return "搜索出错了：所有搜索方式都失败了，请换一个关键词再试。"


# ---------- 文件工具的安全检查（read_local_file 和 save_note 共用） ----------

# 项目根目录 = tools.py 所在的文件夹。文件读写只允许发生在这个目录范围内
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _safe_project_path(filepath, allowed_exts):
    """安全检查：把文件路径限制在项目目录内，且扩展名必须在白名单里。

    参数：
        filepath       模型给的文件路径（可能是相对路径、绝对路径，甚至带 ../）
        allowed_exts   允许的扩展名元组，比如 (".txt", ".md")

    返回：
        检查通过 -> (绝对路径, None)
        检查不通过 -> (None, 明确的错误提示)
    """
    # 0. 参数防御：路径必须是字符串且非空。不做这一步的话，
    #    os.path.join(PROJECT_ROOT, None) 会抛出未捕获的 TypeError（真实崩溃过）
    if not isinstance(filepath, str) or not filepath.strip():
        return None, "文件路径为空或不是有效的字符串。"

    # 1. 统一转成绝对路径：相对路径按项目根目录解析，"..\"这类写法会被规范化处理
    path = os.path.abspath(os.path.join(PROJECT_ROOT, filepath))
    root = os.path.normcase(PROJECT_ROOT)   # normcase：Windows 下路径不分大小写，统一转小写再比
    norm = os.path.normcase(path)

    # 2. 防路径穿越：规范化后的路径必须还在项目目录里面（挡住 ../ 和绝对路径乱指）
    if norm != root and not norm.startswith(root + os.sep):
        return None, f"路径「{filepath}」超出了项目目录范围，只能访问项目目录内的文件。"

    # 3. 防敏感文件：文件名以 . 开头的是隐藏文件（如 .env 里存着 API 密钥），一律禁止
    filename = os.path.basename(norm)
    if filename.startswith("."):
        return None, f"「{filepath}」是隐藏/敏感文件（比如 .env），禁止访问。"

    # 4. 扩展名白名单：只放行指定类型
    if not filename.endswith(tuple(allowed_exts)):
        return None, f"只允许访问 {' / '.join(allowed_exts)} 文件，「{filepath}」不在允许范围内。"

    return path, None


# ---------- 工具 2：读取本地文件 ----------

def read_local_file(filepath, max_chars=2000):
    """读取本地文件工具（.txt / .md 等纯文本文件，仅限项目目录内）。

    参数：
        filepath   文件路径（来自模型输出的 Action Input）
        max_chars  最多返回前多少个字，默认 2000

    返回：
        文件内容的字符串。出错时（文件不存在、越权访问等）不抛异常，
        而是把错误说明当结果返回，这样模型能"看到"失败原因，下一轮可以纠正。
    """
    # 参数防御：路径为 None 或空字符串时直接报错，不往下走
    if not isinstance(filepath, str) or not filepath.strip():
        return "读取失败：文件路径为空，请提供要读取的文件路径。"

    # 再过安全检查：项目目录内 + 只许 .txt / .md + 禁止隐藏文件
    path, err = _safe_project_path(filepath, (".txt", ".md"))
    if err:
        return f"读取失败：{err}"

    try:
        # 大多数文本文件都是 utf-8 编码，先按它读
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return f"读取失败：找不到文件「{filepath}」，请确认路径是否正确。"
    except UnicodeDecodeError:
        # 有些中文文件是 GBK 编码，按 utf-8 读会报错，这里换 GBK 再试一次
        try:
            with open(path, "r", encoding="gbk") as f:
                content = f.read()
        except Exception as e:
            return f"读取失败：文件打不开（{e}）"
    except Exception as e:
        return f"读取失败：{e}"

    if not content:
        return "（这个文件是空的）"
    return content[:max_chars]


# ---------- 工具 3：查询天气 ----------

# 常见中文城市 -> wttr.in 最稳的英文名（英文地理匹配最准，避免中文匹配到错误城市）
_CITY_MAP = {
    "广州": "Guangzhou", "北京": "Beijing", "上海": "Shanghai", "深圳": "Shenzhen",
    "杭州": "Hangzhou", "南京": "Nanjing", "成都": "Chengdu", "武汉": "Wuhan",
    "西安": "Xian", "重庆": "Chongqing", "天津": "Tianjin", "苏州": "Suzhou",
}


# wttr.in 常见英文天气描述 -> 中文。
# 注意：实测 j1 格式下 lang=zh 参数不生效（lang_zh 字段里也是英文原文），
# 所以中文化必须在解析层自己完成，不能指望接口。
_WTTR_ZH_MAP = {
    "sunny": "晴", "clear": "晴",
    "partly cloudy": "多云间晴", "partly cloudy day": "多云间晴", "partly cloudy night": "夜间多云",
    "cloudy": "多云", "overcast": "阴",
    "mist": "薄雾", "fog": "雾", "freezing fog": "冻雾", "haze": "霾",
    "patchy light drizzle": "零星毛毛雨", "light drizzle": "毛毛雨", "drizzle": "毛毛雨",
    "patchy light rain": "零星小雨", "light rain": "小雨",
    "patchy rain possible": "局部有雨", "patchy rain nearby": "局部有雨",
    "light rain shower": "小阵雨", "patchy light rain in area with thunder": "局部雷阵雨",
    "moderate rain at times": "中雨（时大时小）", "moderate rain": "中雨",
    "heavy rain": "大雨", "heavy rain shower": "强阵雨", "torrential rain shower": "暴雨",
    "thundery outbreaks possible": "可能有雷阵雨", "light thunderstorms": "小雷雨",
    "moderate or heavy thunder shower": "中到大雷阵雨", "light snow": "小雪",
    "light snow showers": "小阵雪", "patchy snow possible": "可能有小雪",
    "moderate snow": "中雪", "heavy snow": "大雪", "blowing snow": "吹雪", "blizzard": "暴风雪",
    "light sleet": "小雨夹雪", "light sleet showers": "小雨夹雪阵", "sleet": "雨夹雪",
    "light freezing rain": "小冻雨", "light freezing rain showers": "小阵性冻雨",
    "ice pellets": "冰粒",
}


def _has_hanzi(text):
    """判断文本里是否真的含有汉字（用来识别 lang_zh 其实返回的是英文的情况）。"""
    return any("一" <= ch <= "鿿" for ch in text or "")


def _wttr_desc(hour):
    """从 wttr.in 的片段里取天气描述（保证中文）。

    实测坑：j1 格式下 lang=zh 参数不生效，lang_zh 字段里装的仍是英文原文。
    所以不能"优先信任 lang_zh"——正确做法是：
    英文描述先过映射表翻译成中文；lang_zh 只有真的含汉字才采用。
    """
    zh = hour.get("lang_zh") or []
    zh_value = (zh[0].get("value", "").strip() if zh else "")
    if zh_value and _has_hanzi(zh_value):
        return zh_value  # 接口真返回了中文才采用
    en = hour.get("weatherDesc") or []
    en_value = (en[0].get("value", "") if en else "").strip()
    return _WTTR_ZH_MAP.get(en_value.lower(), en_value)  # 映射表翻译，查不到保留原文


def get_weather(city):
    """查询天气工具：调用免费天气服务 wttr.in（format=j1 JSON，不需要 API Key）。

    返回【今天 + 明天】两天的日期、最低~最高温和天气描述，另有当前实况温度。
    明天的数据必须来自接口的 weather[1]，取不到时如实说"暂无可靠的明天预报"，
    绝不拿当前温度冒充明天温度（这里曾出过事实错误：模型编造"明天 -2°C"）。

    参数：
        city  城市名（来自模型输出的 Action Input），比如 "北京" 或 "Beijing"

    返回：
        多行文本。出错不抛异常，把错误说明当结果返回给模型。
    """
    # 参数防御：城市名为空时直接报错，不浪费网络请求
    if not isinstance(city, str) or not city.strip():
        return "天气查询失败：城市名为空，请提供要查询的城市（如：北京 或 Beijing）。"

    # 清理：模型偶尔会把整句话传进来——去掉开头的"查一下/帮我查"等动词、
    # 中间的"今天/明天"日期词、结尾的"的天气"等尾巴，只留城市名
    city = re.sub(r"^(查一下|查询|查查|帮我查|看看|请问|帮我|我想)", "", city.strip())
    city = re.sub(r"(今天|明天|后天)", "", city)
    city = re.sub(r"的?(天气|气温|温度|预报)$", "", city).strip()
    city = city.strip(" 的,，。?？!！")
    if not city:
        return "天气查询失败：城市名为空，请提供要查询的城市。"

    # 中文城市映射到 wttr.in 最稳的英文名（英文地理匹配最准，避免中文匹配到错误城市）；
    # 没有映射的其他中文城市保留原文并做 URL 编码
    lookup = _CITY_MAP.get(city, city)
    city_encoded = urllib.parse.quote(lookup)

    try:
        # format=j1 返回 JSON：weather[0]=今天、weather[1]=明天（含最低/最高温和分时段描述）。
        # 旧版用 format=3 只有当前实况一行——模型拿不到"明天"数据就会编造温度（真实事故）
        resp = requests.get(
            f"https://wttr.in/{city_encoded}?format=j1&lang=zh",
            headers={"User-Agent": "curl"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return (
            f"天气查询失败：{e}（可能是网络问题，或城市名不认识，"
            "可以试试改用英文/拼音城市名再查一次）"
        )

    weather_list = data.get("weather") or []
    if not weather_list:
        # 匹配失败：明确告诉模型拿不到这个城市的天气，绝不返回别的城市的温度
        return f"无法获取「{city}」的天气：接口没有返回预报数据（可能城市名不匹配），请检查城市名后重试。"

    # 接口实际匹配到的地区如实展示，避免张冠李戴
    area_info = data.get("nearest_area") or [{}]
    area_names = area_info[0].get("areaName") or [{}]
    area_name = (area_names[0].get("value", "") or "").strip() if area_names else ""

    lines = [f"城市：{city}" + (f"（接口匹配地区：{area_name}）" if area_name else "")]

    current = (data.get("current_condition") or [{}])[0]
    if current.get("temp_C"):
        cur_desc = _wttr_desc(current)
        lines.append(f"当前实况：{current['temp_C']}°C" + (f"，{cur_desc}" if cur_desc else ""))

    def _day_line(w, label):
        """拼一行某天的预报：日期 + 最低~最高温 + 中午时段的天气描述。"""
        hours = w.get("hourly") or [{}]
        desc = _wttr_desc(hours[len(hours) // 2])
        return f"{label}（{w.get('date', '?')}）：{w.get('mintempC', '?')}~{w.get('maxtempC', '?')}°C，{desc}"

    lines.append(_day_line(weather_list[0], "今天"))
    # 明天必须来自接口的 weather[1]；取不到就诚实说没有，绝不拿当前温度冒充明天
    if len(weather_list) > 1:
        lines.append(_day_line(weather_list[1], "明天"))
    else:
        lines.append("明天：暂无可靠的明天预报")

    return "\n".join(lines)


# ---------- 工具 4：保存笔记（高风险，需要人工批准后才执行） ----------

def save_note(filename, content, append=False):
    """保存笔记工具：把内容写入项目目录下的 .md / .txt 文件。

    这是"高风险"工具——它会真的往硬盘写东西，所以 Agent 调用它之前，
    必须先经过人工批准（命令行里按 y 确认；网页版点"批准执行"按钮）。
    如果目标文件已存在，审批环节必须提示"将覆盖"，或由用户明确选择追加。

    参数：
        filename  笔记文件名（如 "读书笔记.md"，只能是项目目录内的 .md / .txt）
        content   要写入的完整内容
        append    True 时改为在文件末尾追加（保护已有笔记不被覆盖），默认覆盖写入

    返回：
        成功/失败的说明文字。出错不抛异常，把原因当结果返回给模型。
    """
    # 参数防御：文件名或内容为空时直接报错，不执行写文件
    # （也不允许 " | " not in None 这种比较发生——None 没有 in 操作可用会崩）
    if not isinstance(filename, str) or not filename.strip():
        return "保存失败：文件名为空，请提供要保存的文件名。"
    if not isinstance(content, str) or not content.strip():
        return "保存失败：笔记内容为空，请提供要保存的内容。"

    # 再做和读取文件一样的安全检查：项目目录内 + 只许 .md / .txt + 禁止隐藏文件
    path, err = _safe_project_path(filename, (".md", ".txt"))
    if err:
        return f"保存失败：{err}"

    try:
        # 如果路径里带了子目录（如 "notes/xx.md"），子目录不存在就自动创建
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        existed = os.path.exists(path)  # 记录是新建还是覆盖，写入后告诉模型
        with open(path, "a" if append else "w", encoding="utf-8") as f:
            if append:
                f.write("\n" + content)  # 追加时补一个换行，避免和旧内容粘连
            else:
                f.write(content)

        preview = content[:80] + ("……" if len(content) > 80 else "")
        if append:
            return f"已把新内容追加到「{filename}」末尾（新增 {len(content)} 字）。本次内容开头：{preview}"
        action = "覆盖了原文件" if existed else "新建了文件"
        return f"已成功写入「{filename}」（{action}，共 {len(content)} 字）。开头内容：{preview}"
    except Exception as e:
        return f"保存失败：{e}"


def note_file_exists(filename):
    """检查（安全范围内的）笔记文件是否已存在，供审批环节提示"将覆盖已有文件"。

    返回 (是否存在, 错误提示或 None)。路径非法时返回 (False, 错误提示)。
    只读检查，不写任何东西。
    """
    path, err = _safe_project_path(filename, (".md", ".txt"))
    if err:
        return False, err
    return os.path.exists(path), None


# ---------- 工具 5：保存长期记忆（低风险：只写本地数据库，不碰文件，无需审批） ----------

# 记忆里绝不允许出现的敏感词（API Key、密码等写进记忆库就是长期泄露）
_SENSITIVE_WORDS = ("api_key", "apikey", "密钥", "密码", "password",
                    "secret", "token", ".env", "base_url")


def _is_sensitive_memory(text):
    """判断候选记忆里是否含敏感信息：含敏感词，或疑似文件路径（带 / 且有扩展名）。"""
    low = (text or "").lower()
    if any(w in low for w in _SENSITIVE_WORDS):
        return True
    if ("/" in text or "\\" in text) and re.search(r"\.\w{1,5}$", text.strip()):
        return True
    return False


def save_memory(content, category="fact"):
    """保存长期记忆工具：把内容写入本地 SQLite 记忆表（跨会话可召回）。

    这是"低风险"工具——只写本地数据库，不碰文件系统，因此不需要人工审批。
    和 save_note 的分工：用户说"记住/记一下/以后请记得" -> 用本工具；
    用户明确要求"保存成文件/存成笔记" -> 才用 save_note。

    参数：
        content   要记住的内容（单条长度限制 100 字，超出截断；内容重复时自动去重）
        category  "fact"（事实/结论）或 "preference"（偏好）

    返回：
        成功/失败/重复的说明文字。出错不抛异常，把原因当结果返回给模型。
    """
    # 参数防御 + 单条长度限制
    if not isinstance(content, str) or not content.strip():
        return "保存记忆失败：内容为空，请提供要记住的内容。"
    content = content.strip()[:100]
    # 敏感信息拒绝写入（API Key、密码、路径等写进记忆库就是长期泄露）
    if _is_sensitive_memory(content):
        return "保存记忆失败：内容包含密钥、密码或文件路径等敏感信息，不能写入长期记忆。"
    category = "preference" if str(category).strip().lower() in ("preference", "偏好") else "fact"

    import storage  # 局部导入：只用到记忆表的读写
    added = storage.add_memory_fact(content, category=category, source="agent")
    preview = content[:60] + ("……" if len(content) > 60 else "")
    if added:
        return f"已写入长期记忆（{category}）：{preview}。可在侧边栏「长期记忆」面板查看或删除。"
    return f"这条信息之前已经记过了（已刷新记录时间），没有重复写入：{preview}"
