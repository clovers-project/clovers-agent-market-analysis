import time
import contextlib
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from clovers_agent import CloversAgent, Turn, Event, AgentTools
from clovers.logger import logger
from clovers_agent.config import CONFIG as AGENT_CONFIG
from clovers_agent.api import OpenAIAPI
from .query_symbol import WORKSPACE, query_security_symbol
from .fetch_quotes import (
    fetch_quotes_ohlc,
    resample_ohlc,
    realtime_ohlc_to_md,
    historical_ohlc_to_md,
)
from .stock_quant import relative_features_md, quant_md
from .constants import (
    MARKET_ANALYSIS,
    HTTPX_TIMEOUT,
    STOCK_NEWS_RESEARCH_PROMPT,
    INDEX_NEWS_RESEARCH_PROMPT,
    FUTURES_NEWS_RESEARCH_PROMPT,
    INDUSTRY_NEWS_RESEARCH_PROMPT,
    NEWS_UPDATE_CONTEXT_PROMPT,
    STOCK_ANALYSIS_PROMPT,
)

TOOLS = AgentTools()


@TOOLS.on_startup
async def startup(agent: CloversAgent) -> None:
    global SENTENCE_MODEL, DEEPSEEK_API, ANALYSE_API
    SENTENCE_MODEL = agent.sentence_model
    config = deepcopy(AGENT_CONFIG.apis["deepseek"])
    DEEPSEEK_API = OpenAIAPI(agent.async_client, config)
    ANALYSE_API = agent.api("analyze_security")


@TOOLS.create_category(MARKET_ANALYSIS, "个股/指数/期货等相关功能。包含参数计算、实时行情，新闻分析等功能。")
async def _(agent: CloversAgent, turn: Turn, event: Event):
    return f"""\
## 介绍
本工具组下所有带 symbol 的字段都为带交易所前缀的代码，如：`sh000001`，`sz000001`，仅支持A股的股票与指数。
`ref_index_symbol` 为参考指数代码，默认为 `sh000300`。除非用户指定，否则字段为空。
若不知道股票正式名称或代码，请使用 `query_security_symbol`查询或直接向用户确认，严禁猜测或捏造。

## 下面的工具在一次任务中只能执行一次
- 完整分析特定金融对象时使用 `analyze_security`，该工具是集成了整个 `{MARKET_ANALYSIS}` 工具组的完整工作流，调用此工具时无需调用其他工具。
- 分析多个股票时只比较相对强弱，使用 `compute_stock_relative_features` 
- 仅进行行情分析时候，使用 `fetch_realtime_quotes` 获取实时报价
"""


@TOOLS.register(
    "query_security_symbol",
    "根据股票或指数的名称或代码查询其正式名称和代码",
    {
        "column": {
            "type": "string",
            "description": "查询列，可选 'symbol'（按代码精确查询）或 'name'（按名称匹配，可能返回多个结果）。",
            "enum": ["symbol", "name"],
        },
        "value": {"type": "string", "description": "需要查询的股票或指数的名称或代码"},
    },
    category=MARKET_ANALYSIS,
)
async def _(agent: CloversAgent, turn: Turn, event: Event, column: str, value: str):
    lines = await query_security_symbol(column, value, SENTENCE_MODEL)
    if lines:
        return "\n".join(f"{name} {symbol}" for name, symbol in lines)
    else:
        return "未查询到结果"


@TOOLS.register(
    "fetch_realtime_quotes",
    "获取指定股票或指数实时行情",
    {"symbol": {"type": "string", "description": "股票或指数代码"}},
    category=MARKET_ANALYSIS,
)
async def _(agent: CloversAgent, turn: Turn, event: Event, symbol: str):
    return realtime_ohlc_to_md(await fetch_quotes_ohlc(symbol, "15"))


async def asset_news(
    name: str,
    asset_type: str,
    system_prompt: str,
    usage_counter: dict,
):
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    news_md = WORKSPACE / f"{name}_{asset_type}.md"
    news = None
    if news_md.exists():
        with contextlib.suppress(Exception):
            news = news_md.read_text(encoding="utf-8")
            if (time.time() - news_md.stat().st_mtime) < 14400:
                return news, news_md
    input_text = [f"请根据{datetime.now().strftime("%Y年%m月%d日")}最新信息，为 {name} 撰写一份详细新闻报告。"]
    if news:
        input_text.append(NEWS_UPDATE_CONTEXT_PROMPT)
        input_text.append(news)
    payload = DEEPSEEK_API.build_payload(system_prompt)
    payload["messages"].append({"role": "user", "content": "".join(input_text)})
    payload["thinking"] = {"type": "enabled"}
    payload["tools"] = [  # type: ignore
        {"type": "deepseek_web_search", "name": "deepseek_web_search"},
        {"type": "deepseek_read_url", "name": "deepseek_read_url"},
    ]
    message = await DEEPSEEK_API.call_api(payload, usage_counter, timeout=HTTPX_TIMEOUT)
    news = message["content"]
    news_md.write_text(news, encoding="utf-8")
    return news, news_md


async def analyze_stock(
    stock_symbol: str,
    index_symbol: str,
    news: tuple[str, Path] | None,
    usage_counter: dict,
):
    index_info = await query_security_symbol("symbol", index_symbol, SENTENCE_MODEL)
    if not index_info or len(index_info) > 1:
        index_name = "沪深300"
        index_symbol = "sh000300"
    else:
        index_name, index_symbol = index_info[0]
    try:
        stock_hourly_k = await fetch_quotes_ohlc(symbol=stock_symbol, period="60")
    except Exception:
        logger.error("获取行情数据失败: %s %s", index_name, stock_symbol)
        return news
    stock_daily_k = resample_ohlc(stock_hourly_k, "D")
    source_md = [f"## 个股行情（{stock_symbol}）"]
    stock_15min_k = None
    try:
        stock_15min_k = await fetch_quotes_ohlc(stock_symbol, "15")
    except Exception:
        logger.error("获取实时行情数据失败: %s", stock_symbol)
    else:
        source_md.append(realtime_ohlc_to_md(stock_15min_k))
    source_md.append(historical_ohlc_to_md(stock_hourly_k))
    if stock_15min_k is not None:
        try:
            stock_minutely_k = await fetch_quotes_ohlc(symbol=stock_symbol, period="1")
        except Exception:
            logger.error("获取分钟行情数据失败:  %s", stock_symbol)
        else:
            source_md.append(f"## 量化简报")
            source_md.append(quant_md(stock_minutely_k, stock_15min_k))
    try:
        index_hourly_k = await fetch_quotes_ohlc(symbol=index_symbol, period="60")
    except Exception:
        logger.error("获取指数行情数据失败: %s %s", index_name, index_symbol)
    else:
        index_daily_k = resample_ohlc(index_hourly_k, "D")
        source_md.append(f"## 相对参考指数表现（{index_name}）")
        source_md.append(relative_features_md(stock_daily_k, index_daily_k))
    if news:
        source_md.append(news[0])
    source_md = "\n\n".join(source_md)
    with contextlib.suppress(Exception):
        source_md_file = WORKSPACE / f"{stock_symbol}_source.md"
        source_md_file.write_text(source_md, encoding="utf-8")
    payload = ANALYSE_API.build_payload(STOCK_ANALYSIS_PROMPT)
    payload["messages"].append({"role": "user", "content": source_md})
    message = await ANALYSE_API.call_api(payload, usage_counter, timeout=HTTPX_TIMEOUT)
    analyze_md = message["content"]
    analyze_md_file = WORKSPACE / f"{stock_symbol}.md"
    analyze_md_file.write_text(analyze_md, encoding="utf-8")
    return analyze_md, analyze_md_file


@TOOLS.register(
    "analyze_security",
    "获取指定金融对象的分析报告",
    {
        "name": {"type": "string", "description": "股票/指数/期货/行业名称"},
        "asset_type": {
            "type": "string",
            "description": "金融对象类型，用于匹配相应的分析策略。",
            "enum": ["stock", "index", "futures", "industry"],
        },
        "ref_index_symbol": {"type": "string", "description": "参考指数代码，仅当 `asset_type` 为 `stock` 时有效。"},
    },
    category=MARKET_ANALYSIS,
    required=["name", "asset_type"],
)
async def _(agent: CloversAgent, turn: Turn, event: Event, name: str, asset_type: str, ref_index_symbol: str = "sh000300"):
    match asset_type:
        case "stock":
            stocks_info = await query_security_symbol("name", name, SENTENCE_MODEL)
            if not stocks_info:
                return f"未找到{name}"
            if len(stocks_info) > 1:
                return f"{name} 匹配到多个结果:\n{"\n".join(f"{symbol} {name}" for symbol, name in stocks_info)}"
            name, stock_symbol = stocks_info[0]
            news = await asset_news(name, asset_type, STOCK_NEWS_RESEARCH_PROMPT, turn.usage_counter)
            try:
                result = await analyze_stock(stock_symbol, ref_index_symbol, news, turn.usage_counter)
            except Exception:
                result = news
        case "index":
            result = await asset_news(name, asset_type, INDEX_NEWS_RESEARCH_PROMPT, turn.usage_counter)
        case "futures":
            result = await asset_news(name, asset_type, FUTURES_NEWS_RESEARCH_PROMPT, turn.usage_counter)
        case "industry":
            result = await asset_news(name, asset_type, INDUSTRY_NEWS_RESEARCH_PROMPT, turn.usage_counter)
        case _:
            return "无效的资产类型"
    if not result:
        return "信息收集失败"
    analyze, file = result
    if coro := event.send("file", file):
        with contextlib.suppress(Exception):
            await coro
    return analyze


@TOOLS.register(
    "compute_stock_relative_features",
    "计算指定股票与参考指数的相对特征。",
    {
        "stocks": {"type": "array", "description": "待计算的股票名称列表"},
        "ref_index_symbol": {"type": "string", "description": "参考指数代码"},
    },
    category=MARKET_ANALYSIS,
    required=["stocks"],
)
async def _(agent: CloversAgent, turn: Turn, event: Event, stocks: list[str], ref_index_symbol: str = "sh000300"):
    if not stocks:
        return "stocks 参数不能为空"
    index_info = await query_security_symbol("symbol", ref_index_symbol, SENTENCE_MODEL)
    if not index_info or len(index_info) > 1:
        index_name = "沪深300"
        index_symbol = "sh000300"
    else:
        index_name, index_symbol = index_info[0]
    report = [f"## 参考指数：{index_name}"]
    index_hourly_k = await fetch_quotes_ohlc(symbol=index_symbol, period="60")
    index_daily_k = resample_ohlc(index_hourly_k, "D")
    for stock in stocks:
        symbol = await query_security_symbol("name", stock, SENTENCE_MODEL)
        if not symbol:
            continue
        name, symbol = symbol[0]
        stock_hourly_k = await fetch_quotes_ohlc(symbol=symbol, period="60")
        stock_daily_k = resample_ohlc(stock_hourly_k, "D")
        report.append(f"## {name}")
        report.append(relative_features_md(stock_daily_k, index_daily_k))
    report = "\n\n".join(report)
    return report
