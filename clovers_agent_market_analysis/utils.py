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
    excess_windows=(5, 20, 60),
    rs_window: int = 10,
    corr_window: int = 60,
    capture_window: int = 60,
) -> str:
    windows = (*excess_windows, rs_window, corr_window, capture_window)
    if min(windows) < 1:
        raise ValueError("统计窗口必须大于 0")

    closes = pd.concat([stock_daily_k["close"].rename("stock"), index_daily_k["close"].rename("benchmark")], axis=1).sort_index()
    closes = closes.where(closes.gt(0) & np.isfinite(closes))
    paired_closes = closes.dropna()
    if paired_closes.empty:
        return "相对指标不可用（个股与参考指数没有共同有效收盘价）。"

    as_of = paired_closes.index[-1]
    # 先在完整时间轴上算日收益，避免把停牌或缺失期间的累计涨跌当成单日涨跌。
    daily_returns = closes.loc[:as_of].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    relative_close = paired_closes["stock"] / paired_closes["benchmark"]

    def fmt(value: float, spec: str = ".2%") -> str:
        return format(value, spec) if np.isfinite(value) else "不可用"

    if not daily_returns.empty and daily_returns.index[-1] != as_of:
        return_as_of_note = f"，日收益截至 {daily_returns.index[-1]:%Y-%m-%d}"
    else:
        return_as_of_note = ""
    report = [
        f"统计截至 {as_of:%Y-%m-%d}。个股与参考指数按交易日对齐，各窗口按有效观测计"
        f"（{len(paired_closes)} 个收盘日、{len(daily_returns)} 个日收益样本{return_as_of_note}）。\n",
    ]
    for window in excess_windows:
        if len(paired_closes) <= window:
            report.append(f"- {window} 日收益不可用（样本不足）")
            continue
        start = paired_closes.iloc[-window - 1]
        gross = paired_closes.iloc[-1] / start
        relative_return = gross["stock"] / gross["benchmark"] - 1
        report.append(
            f"- {window} 日收益（起始日 {start.name:%Y-%m-%d}）"
            f"个股 {fmt(gross['stock'] - 1)}，指数 {fmt(gross['benchmark'] - 1)}，相对 {fmt(relative_return)}"
        )

    rs_trend = np.nan
    if len(relative_close) >= rs_window >= 2:
        log_relative_close = np.log(relative_close.tail(rs_window))
        rs_trend = np.expm1(np.polyfit(np.arange(rs_window), log_relative_close, 1)[0])

    risk_returns = daily_returns.tail(corr_window)
    beta = correlation = np.nan
    tolerance = 1e-12
    if len(risk_returns) == corr_window >= 2:
        stock_std = risk_returns["stock"].std()
        benchmark_std = risk_returns["benchmark"].std()
        if benchmark_std > tolerance:
            covariance = risk_returns["stock"].cov(risk_returns["benchmark"])
            beta = covariance / benchmark_std**2
            if stock_std > tolerance:
                correlation = covariance / (stock_std * benchmark_std)
    report.append(f"- {rs_window} 日相对趋势（每期）{fmt(rs_trend, '.3%')}")
    report.append(f"- {corr_window} 日 Beta {fmt(beta, '.2f')}，相关系数 {fmt(correlation, '.2f')}")

    drawdown_label = f"- {corr_window} 日最大回撤"
    if len(paired_closes) > corr_window:
        risk_closes = paired_closes.tail(corr_window + 1).assign(relative=relative_close)
        drawdowns = (risk_closes / risk_closes.cummax() - 1).min()
        report.append(
            f"{drawdown_label} 个股 {fmt(drawdowns['stock'])}，参考指数 {fmt(drawdowns['benchmark'])}，相对净值 {fmt(drawdowns['relative'])}"
        )
    else:
        report.append(f"{drawdown_label} 不可用")

    capture_returns = daily_returns.tail(capture_window)
    for label, mask in (("上涨", capture_returns["benchmark"].gt(0)), ("下跌", capture_returns["benchmark"].lt(0))):
        selected = capture_returns.loc[mask]
        capture = np.nan
        if len(capture_returns) == capture_window and not selected.empty:
            compounded = (1 + selected).prod() - 1
            if abs(compounded["benchmark"]) > tolerance:
                capture = compounded["stock"] / compounded["benchmark"]
        report.append(f"- {capture_window} 日{label}捕获率 {fmt(capture)}（基准{label}日 {len(selected)} 个）")

    excess_returns = daily_returns["stock"] - daily_returns["benchmark"]
    recent_excess = excess_returns.tail(2 * max(windows))
    report.append(f"- 近 {len(recent_excess)} 日跑赢比例 {fmt(recent_excess.gt(0).mean())}")
    past_year_excess = excess_returns.loc[as_of - pd.DateOffset(years=1) :]
    excess_std = past_year_excess.std()
    annualization = np.sqrt(252)
    information_ratio = past_year_excess.mean() / excess_std * annualization if excess_std > tolerance else np.nan
    report.append(
        f"- 近一年跟踪误差 {fmt(excess_std * annualization)}，信息比率 {fmt(information_ratio, '.2f')}"
        f"（{len(past_year_excess)} 个样本，按 252 日年化）"
    )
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
