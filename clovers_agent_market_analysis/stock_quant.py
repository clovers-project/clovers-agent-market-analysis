from collections.abc import Iterable, Sequence
from itertools import takewhile
from typing import Protocol, cast

import numpy as np
import pandas as pd
import talib
from scipy.stats import theilslopes

type _FloatSeries = pd.Series[float]
type _HalfSessionKey = pd.Series[pd.Timestamp] | pd.Series[bool]


class _TheilSlopesResult(Protocol):
    @property
    def slope(self) -> float: ...


PRICE_COLUMNS = ["open", "high", "low", "close"]
QUOTE_COLUMNS = [*PRICE_COLUMNS, "volume", "amount"]
MORNING_END = 11 * 60 + 30
CLOSE_MINUTE = 15 * 60
LONG_WINDOWS = (20, 60)
SHORT_DAYS = 5
BASELINE_DAYS = 20
MIN_MINUTE_BASELINE_DAYS = 3
HIGH_VOLUME_RATIO = 1.5
LOW_VOLUME_RATIO = 0.5
PIVOT_MINUTES = 10


def _complete_bars(quotes: pd.DataFrame, period: int) -> pd.DataFrame:
    if not quotes.empty and (missing := set(QUOTE_COLUMNS).difference(quotes.columns)):
        raise ValueError(f"行情缺少字段 {', '.join(sorted(missing))}")
    bars = quotes.reindex(columns=QUOTE_COLUMNS).apply(pd.to_numeric, errors="coerce").astype(float)
    timestamps = quotes["day"] if "day" in quotes else quotes.index
    index = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="coerce"))
    if index.tz is not None:
        index = index.tz_convert("Asia/Shanghai").tz_localize(None)
    bars.index = index
    bars["minute"] = index.hour * 60 + index.minute
    ends = {*range(570 + period, MORNING_END + 1, period), *range(780 + period, CLOSE_MINUTE + 1, period)}
    now = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
    in_session = bars["minute"].isin(ends) & (index.day_of_week < 5) & (index == index.floor("min"))
    bars = bars.loc[in_session & (index <= now) & ~index.duplicated(keep="last")].sort_index()
    bars["session"] = cast(pd.DatetimeIndex, bars.index).normalize()

    # 1 分钟线允许缺少收盘集合竞价的中间两根，15:00 仍须存在。
    required = ends - {CLOSE_MINUTE - 2, CLOSE_MINUTE - 1} if period == 1 else ends
    body = bars[["open", "close"]]
    finite = cast(pd.DataFrame, np.isfinite(bars[QUOTE_COLUMNS])).all(axis=1)
    valid = (
        finite
        & bars[PRICE_COLUMNS].gt(0).all(axis=1)
        & bars[["volume", "amount"]].ge(0).all(axis=1)
        & bars["high"].ge(body.max(axis=1))
        & bars["low"].le(body.min(axis=1))
    )
    counts = bars["minute"].isin(required).groupby(bars["session"]).sum()
    coverage = counts.eq(len(required)) & valid.groupby(bars["session"]).all()
    sessions = cast(pd.DatetimeIndex, coverage.index)
    complete = sessions[coverage]
    if len(complete):
        # 跳过最新未收盘日期，窗口从最近一个已知缺口之后开始。
        gaps = sessions[~coverage & (sessions < complete[-1])]
        if len(gaps):
            complete = complete[complete > gaps[-1]]
    return bars.loc[bars["session"].isin(complete)]


def _daily_features(bars: pd.DataFrame) -> pd.DataFrame:
    daily = bars.groupby("session").agg({"high": "max", "low": "min", "close": "last", "volume": "sum", "amount": "sum"})
    high, low, close, volume = (daily[column].to_numpy(dtype=np.float64) for column in ("high", "low", "close", "volume"))
    volume_baseline = daily["volume"].shift().rolling(BASELINE_DAYS).mean()
    return daily.assign(
        daily_return=daily["close"].pct_change(fill_method=None),
        volume_baseline=volume_baseline,
        volume_ratio=daily["volume"] / volume_baseline.replace(0, np.nan),
        adx14=talib.ADX(high, low, close, timeperiod=14),
        plus_di14=talib.PLUS_DI(high, low, close, timeperiod=14),
        minus_di14=talib.MINUS_DI(high, low, close, timeperiod=14),
        atr14_pct=talib.ATR(high, low, close, timeperiod=14) / close,
        obv=talib.OBV(close, volume),
    )


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    return "\n".join(f"| {' | '.join(row)} |" for row in (headers, ("---",) * len(headers), *rows))


def _fmt(value: float, spec: str = ".2f", suffix: str = "") -> str:
    return f"{value:{spec}}{suffix}" if np.isfinite(value) else "不可用"


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else np.nan


def _last(series: _FloatSeries) -> float:
    return series.iloc[-1] if len(series) else np.nan


def _window_return(close: _FloatSeries, days: int) -> float:
    return close.iloc[-1] / close.iloc[-days - 1] - 1 if len(close) > days else np.nan


def _trend_md(daily: pd.DataFrame, minute_close: _FloatSeries) -> str:
    close = cast(_FloatSeries, daily["close"])
    rows = [("5 日收益率", _fmt(_window_return(minute_close, SHORT_DAYS), "+.2%"))]
    rows.extend((f"{days} 日收益率", _fmt(_window_return(close, days), "+.2%")) for days in LONG_WINDOWS)
    rows.extend(
        [
            ("ADX14", _fmt(_last(daily["adx14"]))),
            ("+DI14 / -DI14", f"{_fmt(_last(daily['plus_di14']))} / {_fmt(_last(daily['minus_di14']))}"),
        ]
    )
    slopes = []
    ranges = []
    for days in LONG_WINDOWS:
        path = close.tail(days + 1)
        slope = np.nan
        if len(path) > days:
            fit = cast(_TheilSlopesResult, theilslopes(np.log(path.to_numpy(dtype=np.float64))))
            slope = np.expm1(fit.slope)
        slopes.append(_fmt(slope, "+.3%"))
        window = daily.tail(days)
        bounds = "不可用"
        if len(window) == days:
            high = cast(_FloatSeries, window["high"]).max()
            low = cast(_FloatSeries, window["low"]).min()
            position = _ratio(close.iloc[-1] - low, high - low)
            bounds = f"高 {_fmt(high)} / 低 {_fmt(low)} / 位置 {_fmt(position, '.2%')}"
        ranges.append((f"{days} 日高低点及收盘位置", bounds))
    rows.append(("Theil-Sen 日斜率（20 日 / 60 日）", " / ".join(slopes)))
    return _table(("指标", "数值"), [*rows, *ranges])


def _flow_window(daily: pd.DataFrame, days: int) -> tuple[str, ...]:
    window = daily.tail(days)
    if len(window) < days:
        return ("不可用",) * 6

    volume = cast(_FloatSeries, window["volume"])
    total_volume = volume.sum()
    high, low = window["high"], window["low"]
    close = cast(_FloatSeries, window["close"])
    close_location = ((2 * close - high - low) / (high - low).replace(0, np.nan)).fillna(0)
    cmf = _ratio((close_location * volume).sum(), total_volume)
    vwap = _ratio(window["amount"].sum(), total_volume)
    volume_baseline = cast(_FloatSeries, window["volume_baseline"])
    volume_ratio = _ratio(volume.mean(), volume_baseline.iloc[0])

    path = daily.tail(days + 1)
    mfi = obv_change = np.nan
    if len(path) > days:
        obv = cast(_FloatSeries, path["obv"])
        obv_change = obv.iloc[-1] - obv.iloc[0]
        if total_volume > 0:
            inputs = (path[column].to_numpy(dtype=np.float64) for column in ("high", "low", "close", "volume"))
            mfi = talib.MFI(*inputs, timeperiod=days)[-1]

    returns = window["daily_return"]
    covered = int((returns.notna() & window["volume_ratio"].notna()).sum())
    counts = "不可用"
    if covered:
        heavy = window["volume_ratio"].ge(HIGH_VOLUME_RATIO)
        up, down = (heavy & returns.gt(0)).sum(), (heavy & returns.lt(0)).sum()
        counts = f"{up} / {down}"
        if covered < days:
            counts += f"（覆盖 {covered} 日）"
    return (
        _fmt(cmf, ".3f"),
        _fmt(mfi),
        _fmt(obv_change, "+,.0f"),
        _fmt(_ratio(close.iloc[-1], vwap) - 1, "+.2%"),
        _fmt(volume_ratio, suffix=" 倍"),
        counts,
    )


def _flow_md(daily: pd.DataFrame) -> str:
    labels = (
        "CMF",
        "MFI",
        "OBV 变化（股）",
        "收盘价与 VWAP 偏离",
        "成交量相对历史同期比率",
        "放量上涨 / 放量下跌（天）",
    )
    columns = [_flow_window(daily, days) for days in LONG_WINDOWS]
    table = _table(("指标", "20 日", "60 日"), zip(labels, *columns))
    return (
        f"{table}\n\n"
        f"量比比较窗口日均量与窗口前 {BASELINE_DAYS} 日均量。"
        f"放量日的成交量达到各自前 {BASELINE_DAYS} 日均量的 {HIGH_VOLUME_RATIO:g} 倍。"
    )


def _risk_md(daily: pd.DataFrame) -> str:
    close = cast(_FloatSeries, daily["close"])
    rows = [("ATR14%", _fmt(_last(daily["atr14_pct"]), ".2%"))]
    for days in LONG_WINDOWS:
        path = close.tail(days + 1)
        drawdown = (1 - path / path.cummax()).max() if len(path) > days else np.nan
        rows.append((f"{days} 日最大回撤", _fmt(drawdown, ".2%")))
    short_days, long_days = LONG_WINDOWS
    log_close = cast(_FloatSeries, np.log(close))
    log_returns = log_close.diff().dropna()
    volatility_ratio = np.nan
    if len(log_returns) >= long_days:
        volatility_ratio = _ratio(log_returns.tail(short_days).std(), log_returns.tail(long_days).std())
    returns = cast(_FloatSeries, daily["daily_return"])
    streak = sum(1 for _ in takewhile(lambda change: change < 0, returns.iloc[::-1]))
    rows.extend(
        [
            ("20 日 / 60 日波动率比值", _fmt(volatility_ratio, suffix=" 倍")),
            ("当前连续下跌天数", str(streak) if len(close) > 1 else "不可用"),
        ]
    )
    return _table(("指标", "数值"), rows)


def _half_session_keys(minutes: pd.DataFrame) -> list[_HalfSessionKey]:
    return [minutes["session"], minutes["minute"].gt(MORNING_END)]


def _extreme(values: _FloatSeries, limit: float, *, largest: bool, spec: str, suffix: str = "") -> str:
    valid = values.dropna()
    if valid.empty:
        return "不可用"
    time = cast(pd.Timestamp, valid.idxmax() if largest else valid.idxmin())
    value = cast(float, valid.at[time])
    qualifies = value > limit if largest else value < limit
    return f"{time:%m-%d %H:%M} {_fmt(value, spec, suffix)}" if qualifies else "无"


def _pivot_md(minutes: pd.DataFrame) -> str:
    flank = PIVOT_MINUTES
    peaks = list[pd.DataFrame]()
    troughs = list[pd.DataFrame]()
    for _, block in minutes.groupby(_half_session_keys(minutes), sort=False):
        high, low, close = block["high"], block["low"], block["close"]
        high_band, low_band = high.rolling(flank).max(), low.rolling(flank).min()
        left_high, right_high = high_band.shift(), high_band.shift(-flank)
        left_low, right_low = low_band.shift(), low_band.shift(-flank)
        clocks = block["minute"]
        continuous = clocks.shift(-flank).sub(clocks.shift(flank)).eq(2 * flank)
        forward_volume = block[["volume", "reference_volume"]].rolling(flank).sum().shift(-flank)
        forward = pd.DataFrame(
            {
                "after_return": close.shift(-flank) / close - 1,
                "after_volume_ratio": forward_volume["volume"] / forward_volume["reference_volume"].replace(0, np.nan),
            }
        )
        peak = continuous & high.gt(left_high) & high.ge(right_high)
        trough = continuous & low.lt(left_low) & low.le(right_low)
        peaks.append(
            forward.assign(
                kind="高点",
                price=high,
                prominence=high / np.maximum(left_low, right_low) - 1,
            ).loc[peak]
        )
        troughs.append(
            forward.assign(
                kind="低点",
                price=low,
                prominence=np.minimum(left_high, right_high) / low - 1,
                rebound=right_high / low - 1,
            ).loc[trough]
        )

    points = pd.concat([pd.concat(side).nlargest(3, "prominence") for side in (peaks, troughs)]).sort_index()
    if points.empty:
        return "本窗口内无已确认拐点。"
    rows = (
        (
            f"{point.Index:%m-%d %H:%M}",
            point.kind,
            _fmt(point.price),
            _fmt(point.after_return, "+.2%"),
            _fmt(point.rebound, "+.2%") if point.kind == "低点" else "不适用",
            _fmt(point.after_volume_ratio, suffix=" 倍"),
        )
        for point in points.itertuples()
    )
    return _table(("拐点", "类型", "价格", f"{flank} 分钟后涨跌", f"后 {flank} 分钟最大反弹", f"后 {flank} 分钟量比"), rows)


def _short_md(minutes: pd.DataFrame, dates: pd.DatetimeIndex) -> str:
    if len(dates) < SHORT_DAYS:
        return f"样本不足（需要 {SHORT_DAYS} 个完整交易日，当前 {len(dates)} 日）。"
    window = minutes.loc[minutes["session"].isin(dates[-SHORT_DAYS:])].copy()
    keys = ["session", "minute"]
    same_minute_volume = minutes.pivot(index=keys[0], columns=keys[1], values="volume")
    # 基准只使用当天之前的同钟点成交量。
    baseline = same_minute_volume.shift().rolling(BASELINE_DAYS, min_periods=MIN_MINUTE_BASELINE_DAYS).median()
    window["reference_volume"] = baseline.stack().reindex(pd.MultiIndex.from_frame(window[keys])).to_numpy()
    volume_ratio = window["volume"] / window["reference_volume"].replace(0, np.nan)

    half_sessions = _half_session_keys(window)
    blocks = window.groupby(half_sessions, sort=False)
    five_minute = blocks[["volume", "reference_volume"]].transform(lambda series: series.rolling(5).sum())
    ratio5 = five_minute["volume"] / five_minute["reference_volume"].replace(0, np.nan)
    consecutive = window["minute"].sub(blocks["minute"].shift(9)).eq(9)
    change5 = ratio5.sub(ratio5.groupby(half_sessions).shift(5)).where(consecutive)

    cumulative = window.groupby("session")[["amount", "volume"]].cumsum()
    minute_vwap = _ratio(_last(window["amount"]), _last(window["volume"]))
    session_vwap = _ratio(_last(cumulative["amount"]), _last(cumulative["volume"]))
    high_volume = _extreme(volume_ratio, HIGH_VOLUME_RATIO, largest=True, spec=".2f", suffix=" 倍")
    low_volume = _extreme(volume_ratio, LOW_VOLUME_RATIO, largest=False, spec=".2f", suffix=" 倍")
    largest_increase = _extreme(change5, 0, largest=True, spec="+.2f")
    largest_decrease = _extreme(change5, 0, largest=False, spec="+.2f")
    last_time = cast(pd.DatetimeIndex, window.index)[-1]
    table = _table(
        ("指标", "数值"),
        [
            ("分钟级成交量异常（放量 / 缩量）", f"{high_volume} / {low_volume}"),
            ("5 分钟成交量变化（量比最大增 / 减）", f"{largest_increase} / {largest_decrease}"),
            (f"分钟级 VWAP（{last_time:%m-%d %H:%M}）", f"单根 {_fmt(minute_vwap)} / 日内累计 {_fmt(session_vwap)}"),
        ],
    )
    return (
        f"{table}\n\n"
        f"量比基准为过去最多 {BASELINE_DAYS} 日的同钟点成交量中位数，至少需要 {MIN_MINUTE_BASELINE_DAYS} 日。"
        f"分钟异常阈值为超过 {HIGH_VOLUME_RATIO:g} 倍或低于 {LOW_VOLUME_RATIO:g} 倍。"
        f"5 分钟变化比较同一交易时段内相邻两个 5 分钟量比。\n\n"
        f"{_pivot_md(window)}"
    )


def quant_md(stock_minutely_k: pd.DataFrame, stock_15min_k: pd.DataFrame) -> str:
    """接收同一股票的新浪 1 分钟与 15 分钟行情，返回 Markdown 量化简报。"""
    minutes = _complete_bars(stock_minutely_k, period=1)
    daily = _daily_features(_complete_bars(stock_15min_k, period=15))
    minute_close = cast(_FloatSeries, minutes.groupby("session")["close"].last())
    daily_dates = cast(pd.DatetimeIndex, daily.index)
    minute_dates = cast(pd.DatetimeIndex, minute_close.index)
    daily_date = daily_dates[-1].date().isoformat() if len(daily_dates) else "不可用"
    minute_date = minute_dates[-1].date().isoformat() if len(minute_dates) else "不可用"
    md = [f"日线截至 {daily_date} 5 日收益和近 {SHORT_DAYS} 日短线分析截至 {minute_date}"]
    md.append(f"**趋势判断**\n\n{_trend_md(daily, minute_close)}")
    md.append(f"**资金与量价**\n\n{_flow_md(daily)}")
    md.append(f"**风险判断**\n\n{_risk_md(daily)}")
    md.append(f"**短线行为**\n\n{_short_md(minutes, minute_dates)}")
    return "\n\n".join(md)
