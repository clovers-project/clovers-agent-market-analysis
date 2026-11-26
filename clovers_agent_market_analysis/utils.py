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


def fmt_large_num(val):
    if pd.isna(val):
        return ""
    if abs(val) >= 100000:
        return f"{val:.2e}"
    return f"{val:.2f}"


def ohlc_to_md(ohlc: pd.DataFrame):
    for col in ["volume", "amount"]:
        if col in ohlc.columns:
            ohlc[col] = ohlc[col].map(fmt_large_num)
    ohlc["return"] = ohlc["close"].pct_change().map(lambda x: "-" if pd.isna(x) else f"{x:.2%}")
    # 1. 表头
    header = f"{ohlc.index.name or 'time'}|" + "|".join(map(str, ohlc.columns))
    # 2. 最简分界线
    divider = "|".join("-" * (len(ohlc.columns) + 1))
    # 3. 数据行
    rows = ["|".join(map(str, row)) for row in ohlc.itertuples(index=True)]
    return "\n".join((header, divider, *rows))


async def fetch_quotes_ohlc(symbol: str, period: str):
    ohlc = await asyncio.to_thread(ak.stock_zh_a_hist_min_sina, symbol=symbol, period=period)
    ohlc = ohlc.rename(columns={"day": "datetime"})
    ohlc["datetime"] = pd.to_datetime(ohlc["datetime"])
    ohlc["open"] = pd.to_numeric(ohlc["open"], errors="coerce")
    ohlc["close"] = pd.to_numeric(ohlc["close"], errors="coerce")
    ohlc["high"] = pd.to_numeric(ohlc["high"], errors="coerce")
    ohlc["low"] = pd.to_numeric(ohlc["low"], errors="coerce")
    ohlc["volume"] = pd.to_numeric(ohlc["volume"], errors="coerce")
    ohlc["amount"] = pd.to_numeric(ohlc["amount"], errors="coerce")
    return ohlc.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").set_index("datetime")


def resample_ohlc(df: pd.DataFrame, period: str):
    return (
        df.resample(period)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "amount": "sum"})
        .dropna(subset=["open"])
    )


def realtime_ohlc_to_md(minute_k: pd.DataFrame):
    today = cast(pd.DatetimeIndex, minute_k.index).normalize().unique()[-1]
    minute_k = minute_k[today:].rename(index=lambda x: x.strftime("%H:%M"))
    return f"### 实时\n\n{ohlc_to_md(minute_k)}"


def historical_ohlc_to_md(hourly_k: pd.DataFrame):
    report = []
    dates = cast(pd.DatetimeIndex, hourly_k.index).normalize().unique()
    now = dates[-1]
    start_3d = dates[-3]
    start_15d = dates[-15]
    start_1y = now - pd.DateOffset(years=1)
    report.append("### 3日")
    report.append(ohlc_to_md(hourly_k[start_3d:].rename(index=lambda x: x.strftime("%Y-%m-%d %H:00"))))
    report.append("### 15日")
    report.append(ohlc_to_md(resample_ohlc(hourly_k.loc[start_15d:], "D").rename(index=lambda x: x.strftime("%Y-%m-%d"))))
    report.append("### 1年")
    report.append(ohlc_to_md(resample_ohlc(hourly_k.loc[start_1y:], "ME").rename(index=lambda x: x.strftime("%Y-%m"))))
    return "\n\n".join(report)


def relative_features_md(
    stock_daily_k: pd.DataFrame,
    index_daily_k: pd.DataFrame,
    excess_windows=(5, 20, 60),  # 超额收益周期
    rs_window=10,  # RS 窗口
    corr_window=60,  # 滚动相关性窗口
    capture_window=60,  # 上涨/下跌捕获率滚动窗口
):

    df = pd.concat(
        [stock_daily_k["close"].rename("stock_close"), index_daily_k["close"].rename("index_close")],
        axis=1,
        join="inner",
    ).dropna()
    stock_ret = df["stock_ret"] = df["stock_close"].pct_change()
    index_ret = df["index_ret"] = df["index_close"].pct_change()
    df["excess_ret"] = stock_ret - index_ret
    excess_ret = df[["excess_ret"]]  # excess_ret 算 Sharpe 需要保留更多数据
    length = min(len(df), 2 * max(excess_windows[-1], rs_window, corr_window, capture_window))
    df = df.tail(length)
    for x in excess_windows:
        stock_ret = df["stock_close"].pct_change(x)
        index_ret = df["index_close"].pct_change(x)
        df[f"relative_return_{x}d"] = (1 + stock_ret) / (1 + index_ret) - 1
    # RS 移动平均值、RS 变化、RS 均线斜率
    rs = df["stock_close"] / df["index_close"]

    def calc_slope(x):
        y = x.to_numpy()
        t = np.arange(len(y))
        return np.polyfit(t, y, 1)[0]

    df["rs_slope"] = pd.Series(np.log(rs)).rolling(rs_window).apply(calc_slope, raw=False)
    stock_ret = df["stock_ret"]
    index_ret = df["index_ret"]
    df["rolling_corr"] = stock_ret.rolling(corr_window).corr(index_ret)
    up_stock = (1 + stock_ret.where(index_ret > 0, 0)).rolling(capture_window).apply(np.prod, raw=True)
    up_index = (1 + index_ret.where(index_ret > 0, 0)).rolling(capture_window).apply(np.prod, raw=True)
    down_stock = (1 + stock_ret.where(index_ret < 0, 0)).rolling(capture_window).apply(np.prod, raw=True)
    down_index = (1 + index_ret.where(index_ret < 0, 0)).rolling(capture_window).apply(np.prod, raw=True)
    df["upside_capture"] = (up_stock - 1).div((up_index - 1).replace(0, np.nan))
    df["downside_capture"] = (down_stock - 1).div((down_index - 1).replace(0, np.nan))
    # 10. 相对收益 Sharpe：全期超额收益年化夏普
    now = df.index[-1]
    last_y = now - pd.DateOffset(years=1)
    excess_ret = excess_ret[last_y:]["excess_ret"]
    excess_std = excess_ret.std()
    if excess_std == 0 or np.isnan(excess_std):
        relative_sharpe = np.nan
    else:
        relative_sharpe = excess_ret.mean() / excess_std * np.sqrt(252)
    last = df.iloc[-1]
    # 12. 相对收益胜率
    report = [f"{x}D 相对收益率:{last[f"relative_return_{x}d"]:.2%}" for x in excess_windows]
    report.append(f"{rs_window}D RS对数斜率: {last["rs_slope"]:.3g}")
    report.append(f"{corr_window}D 滚动相关性: {last['rolling_corr']:.2%}")
    report.append(f"{capture_window}D 上涨捕获率: {last['upside_capture']:.2%}")
    report.append(f"{capture_window}D 下跌捕获率: {last['downside_capture']:.2%}")
    report.append(f"近{length}日跑赢指数交易日占比: {(df["excess_ret"] > 0).mean():.2%}")
    report.append(f"相对信息比率: {relative_sharpe:.2f}")
    return "\n".join(report)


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
