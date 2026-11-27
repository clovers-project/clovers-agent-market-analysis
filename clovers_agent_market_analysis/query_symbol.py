import asyncio
import numpy as np
import pandas as pd
import akshare as ak
from typing import cast
from pathlib import Path
from datetime import datetime
from collections import OrderedDict
from clovers_agent.config import CONFIG as AGENT_CONFIG
from clovers_agent.embedding import batch_similarity
from sentence_transformers import SentenceTransformer

WORKSPACE = Path(AGENT_CONFIG.path) / "market_analysis"
SECURITY_SYMBOL_CSV = WORKSPACE / "security_symbol.csv"


class CacheDict[K, V]:
    def __init__(self, maxsize: int = 1000):
        self.maxsize = maxsize
        self._cache = OrderedDict[K, V]()

    def __contains__(self, key: K):
        return key in self._cache

    def __getitem__(self, key: K):
        if key not in self._cache:
            raise KeyError(key)
        self._cache.move_to_end(key)
        return self._cache[key]

    def __setitem__(self, key: K, value: V):
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)

    def clear(self):
        self._cache.clear()


def fmt_stock_code(symbol: str) -> str:
    """
    将股票代码补齐成6位
    """
    symbol = "".join(x for x in symbol if x in "0123456789")
    symbol_l = len(symbol)
    if symbol_l < 6:
        return symbol.zfill(6)
    elif symbol_l > 6:
        raise ValueError(f"股票代码长度不能超过6位: {symbol}")
    else:
        return symbol


def fmt_stock_prefix(symbol: str) -> str:
    """
    将股票代码格式化为带交易所前缀的代码。

    Args:
        symbol (str): 纯数字股票代码，如 "600000"

    Returns:
        str: 带前缀的代码，如 "sh600000"

    Examples:
        >>> format_stock_code("600000")
        'sh600000'
        >>> format_stock_code("000001")
        'sz000001'
        >>> format_stock_code("920000")
        'bj920000'
    """
    if symbol.startswith(("000", "001", "002", "003", "300", "301", "302")):
        return "sz"
    elif symbol.startswith(("600", "601", "603", "605", "688", "689")):
        return "sh"
    elif symbol.startswith("920"):
        return "bj"
    elif symbol.startswith(("0", "3")):
        return "sz"
    elif symbol.startswith("6"):
        return "sh"
    elif symbol.startswith(("9")):
        return "bj"
    else:
        raise ValueError(f"无法识别的股票代码: {symbol}")


def fmt_stock_symbol(symbol: str) -> str:
    symbol = fmt_stock_code(symbol)
    return f"{fmt_stock_prefix(symbol)}{symbol}"


async def update_security_symbol_data():
    """
    更新股票代码数据
    """
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    stock_codes = await asyncio.to_thread(ak.stock_info_a_code_name)
    stock_codes = stock_codes.rename(columns={"code": "symbol"})
    stock_codes["name"] = stock_codes["name"].astype(str).str.replace(" ", "")
    stock_codes["symbol"] = stock_codes["symbol"].map(fmt_stock_symbol)
    stock_codes = stock_codes.dropna(subset=["symbol"])
    index_codes = await asyncio.to_thread(ak.index_zh_spot_sina)
    index_codes = index_codes.rename(columns={"代码": "symbol", "名称": "name"})[["symbol", "name"]]
    index_codes["name"] = index_codes["name"].astype(str).str.replace(" ", "")
    symbol_data = pd.concat([stock_codes, index_codes], ignore_index=True)
    symbol_data.to_csv(SECURITY_SYMBOL_CSV, index=False, encoding="utf-8")
    return symbol_data


QUERY_SYMBOL_CACHE = CacheDict[str, tuple[str, str]](50)


async def query_security_symbol(
    column: str,
    value: str,
    sentence_model: SentenceTransformer,
    limit: int = 10,
) -> list[tuple[str, str]] | None:
    """
    根据股票名称或代码查询股票信息
    """
    if column == "symbol":

        def query_fn_symbol(df: pd.DataFrame):
            return df[df["symbol"] == value]

        query_fn = query_fn_symbol
    elif column == "name":

        def query_fn_name(df: pd.DataFrame):
            result = df[df["name"] == value]
            if not result.empty:
                return result
            result = df[df["name"].astype(str).str.contains(value, regex=False)]
            if not result.empty:
                return result
            names = df["name"].astype(str).tolist()
            scores = batch_similarity(names, value, sentence_model)
            df["similarity"] = scores
            df = df.sort_values(by="similarity", ascending=False).head(limit)
            threshold = df["similarity"].mean()
            return df[df["similarity"] >= threshold]

        query_fn = query_fn_name

    else:
        return None
    cache_key = f"{column}:{value}"
    if cache_key in QUERY_SYMBOL_CACHE:
        return [QUERY_SYMBOL_CACHE[cache_key]]
    if not SECURITY_SYMBOL_CSV.exists():
        stock_codes = await update_security_symbol_data()
    else:
        stock_codes = pd.read_csv(SECURITY_SYMBOL_CSV, dtype=str, encoding="utf-8")
    result = query_fn(stock_codes)
    if result.empty:
        now = datetime.now()
        today_9am = now.replace(hour=9, minute=0, second=0, microsecond=0).timestamp()
        yest_15pm = today_9am - 18 * 3600
        st_mtime = SECURITY_SYMBOL_CSV.stat().st_mtime
        if st_mtime < yest_15pm or (st_mtime < today_9am and now.timestamp() > today_9am):
            stock_codes = await update_security_symbol_data()
            result = query_fn(stock_codes)
            if result.empty:
                return None
        else:
            return None
    infos = []
    for info in result.to_dict(orient="records"):
        symbol = info["symbol"]
        name = info["name"]
        item = (name, symbol)
        QUERY_SYMBOL_CACHE[f"symbol:{symbol}"] = item
        QUERY_SYMBOL_CACHE[f"name:{name}"] = item
        infos.append(item)
    return infos
