import asyncio
import numpy as np
import pandas as pd
import akshare as ak
from typing import cast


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
