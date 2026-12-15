# Experimental portfolio project. Not backtested. Not investment advice.
"""
2-WAY PLANNER v7.0 — định lượng hoá + chỉ báo chất lượng
============================================================================
Kế thừa toàn bộ v6 (regime, RR filter, volume profile, calibration hook…) và
bổ sung theo vòng nhận xét thứ hai. v7 THÊM:
  [#1] LUÔN hiển thị p_win + EV (pipeline score→p_win→EV→trade), ghi rõ khi
       xác suất mới chỉ là heuristic "chưa hiệu chỉnh".
  [#2] Cổng edge KHÔNG chỉ dựa khoảng cách điểm: có "confluence override" —
       nhiều nhóm đồng thuận thì hạ ngưỡng để không bỏ lỡ setup tốt.
  [#3] Chất lượng vùng SR: đếm touch + age, mức test nhiều lần khoẻ hơn.
  [#4] ADX/DMI: EMA "trend" nhưng ADX yếu → coi là sideway (lọc tín hiệu giả).
  [#5] Bollinger Band Width + squeeze, gộp với ATR để định regime volatility.
  [#6] Phân biệt break vs break+retest.
  [#7] Liquidity sweep (quét thanh khoản/stop-hunt).
  [#8] RVOL + effort-vs-result (khối lượng lớn mà giá không đi → hấp thụ).
  [#9] MTF top-down: thêm bias khung cao hơn một bậc so với confirm TF.
  [#10] Relative strength vs BTC: coin khoẻ hơn BTC thì bớt phạt LONG khi BTC đỏ.
  [#11][#12] factor_report(csv): win-rate & lift theo TỪNG nhóm điểm (module nào lời/lỗ).
  [#13] FACTOR BARS trực quan (■■■□□) để thấy ngay vì sao bot quyết định.
Cố ý CHƯA thêm: delta volume thật (cần dữ liệu orderflow/tick, spot klines không có).

--- Tính năng lõi kế thừa từ v6 ---
Kế thừa toàn bộ tính năng v5.2 (đa sàn, đa coin, outlook 1W/1M, sparkline,
rich UI, ghi CSV) NHƯNG viết lại lõi phân tích để xử lý các điểm yếu đã nêu:

CÁI GÌ THAY ĐỔI SO VỚI v5 (và vá lỗi nào trong bản nhận xét):
  [#2] Bỏ ĐẾM TRÙNG: điểm được gom thành các NHÓM TRỰC GIAO, mỗi nhóm bị
       chặn trần. RSI tối đa 20 điểm (trước tới 50), trend chỉ tính MỘT lần.
  [#3] RSI không còn là "cứ oversold là LONG": bị KHOÁ theo regime — fade
       ngược trend trong lúc volatility bung ra bị triệt tiêu.
  [#4] Divergence dựa trên PIVOT xác nhận (không còn so slope thô).
  [#5] REGIME thật: volatility (nén/thường/bung) + trend/range, dùng để chặn
       chiến lược sai bối cảnh.
  [#10] S/R có thêm VOLUME PROFILE (POC/VAH/VAL) gộp với swing/wick.
  [#14] BỘ LỌC RR tối thiểu: RR(tới TP1) < MIN_RR -> NO_TRADE.
  [#8]  BTC ảnh hưởng được scale theo TƯƠNG QUAN cuộn (rolling corr), trần ±15.
  [#1/#13] LỚP XÁC SUẤT + HIỆU CHỈNH (calibration): nếu có model đã train từ
       log/backtest (edge_model.pkl) thì confidence = xác suất thắng ĐÃ hiệu
       chỉnh; nếu chưa có thì vẫn chạy heuristic NHƯNG ghi rõ "chưa hiệu chỉnh".
  [LSTM] Vá rò rỉ scaler (fit chỉ trên phần train theo thời gian) + train lại
       định kỳ (walk-forward). MẶC ĐỊNH TẮT tới khi được kiểm chứng.

Các nâng cấp bật-sẵn theo mặc định: regime gate, bỏ đếm trùng, RR filter,
volume-profile S/R, pivot divergence, BTC theo tương quan.
Các nâng cấp bật-khi-có-dữ-liệu: lớp xác suất/calibration, cổng EV, LSTM,
sizing theo Kelly/vol-target (xem phần CONFIG).

Cài: pip install requests pandas numpy scipy rich  (tuỳ chọn: scikit-learn joblib plotext tensorflow)
Chạy: python planner_v7.py     — Dừng: Ctrl+C
Phân tích module: python -c "import planner_v7 as P; P.factor_report('signals_log.csv')"
"""
from __future__ import annotations
import math
import sys
import time
import os
import json
import pickle
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
from collections import OrderedDict

import requests
from requests.adapters import HTTPAdapter
try:
    from urllib3.util.retry import Retry
except Exception:
    Retry = None
import pandas as pd
import numpy as np

try:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.isotonic import IsotonicRegression
    from sklearn.preprocessing import StandardScaler
    SK_OK = True
except Exception:
    SK_OK = False

# ---- Rich UI (optional) ----
try:
    from rich.console import Console, Group
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box
    RICH_OK = True
    console = Console()
except Exception:
    RICH_OK = False
    console = None

# ===========================================================================
# CONFIG cải tiến (chỉnh ở đây)
# ===========================================================================
MIN_RR = 1.5              # [#14] RR tối thiểu tới TP1, dưới mức này -> NO_TRADE
USE_EV_GATE = False       # [#1] chỉ bật khi đã có model hiệu chỉnh -> chặn EV<=0
EDGE_MODEL_PATH = "edge_model.pkl"   # model xác suất (train bằng train_edge_model)
USE_LSTM_LEAN = False     # tắt mặc định: xem ghi chú LSTM ở dưới
LSTM_RETRAIN_HOURS = 24   # train lại định kỳ (walk-forward) nếu bật
VOL_TARGET_PCT = 0.0      # >0 để bật sizing theo mục tiêu biến động (vd 0.01)
KELLY_FRACTION = 0.0      # >0 để bật fractional Kelly (vd 0.25), cần p_win hiệu chỉnh

BINANCE_SPOT = "https://api.binance.com"
BYBIT_SPOT = "https://api.bybit.com"
MEXC_SPOT = "https://api.mexc.com"
EXCHANGES = ("binance", "bybit", "mexc")
EXCHANGE_MENU = {"1": "binance", "2": "mexc", "3": "bybit"}
SYMBOL_MENU = {
    "1": "BTCUSDT", "2": "ETHUSDT", "3": "BNBUSDT",
    "4": "SOLUSDT", "5": "XRPUSDT", "6": "ADAUSDT",
    "7": "AVAXUSDT", "8": "DOTUSDT", "9": "DOGEUSDT",
}
TF_PRESETS = {"1": ("15m", "1h"), "2": ("1h", "4h"), "3": ("4h", "1d")}
TF_MAP_BINANCE = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
TF_MAP_BYBIT = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": "D"}
TF_MAP_MEXC = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "60m", "4h": "4h", "1d": "1d"}
TF_MAPS = {"binance": TF_MAP_BINANCE, "bybit": TF_MAP_BYBIT, "mexc": TF_MAP_MEXC}
TF_LADDER = ["1m", "5m", "15m", "1h", "4h", "1d"]   # [#9] thang khung thời gian


def higher_tf(tf: str) -> Optional[str]:
    """Khung cao hơn một bậc (để lọc trend top-down 4H→1H→15m)."""
    try:
        i = TF_LADDER.index(tf)
    except ValueError:
        return None
    nxt = TF_LADDER[min(i + 1, len(TF_LADDER) - 1)]
    return nxt if nxt != tf else None


def normalize_exchange(name: str) -> str:
    name = (name or "").strip().lower()
    if name in ("bnb", "binance"): return "binance"
    if name in ("bb", "bybit"): return "bybit"
    if name in ("mx", "mexc"): return "mexc"
    return name


def normalize_symbol(symbol: str) -> str:
    return (symbol or "").strip().upper().replace("/", "").replace("-", "")


def map_interval(exchange: str, tf: str) -> str:
    ex = normalize_exchange(exchange)
    if ex not in TF_MAPS:
        raise ValueError(f"Exchange '{exchange}' not supported. Choose: {', '.join(EXCHANGES)}")
    tf = (tf or "").strip()
    if tf not in TF_MAPS[ex]:
        raise ValueError(f"Timeframe '{tf}' not supported for {ex}.")
    return TF_MAPS[ex][tf]


# ===========================================================================
# HTTP session + retry
# ===========================================================================
def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "planner-v6/1.0"})
    if Retry is not None:
        retry = Retry(total=3, backoff_factor=0.7,
                      status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=frozenset(["GET"]),
                      respect_retry_after_header=True)
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("https://", adapter); s.mount("http://", adapter)
    return s


SESSION = _make_session()
HTTP_TIMEOUT = 10


def http_get_json(url: str, params: dict):
    r = SESSION.get(url, params=params, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return r.json()


# ===========================================================================
# TTL cache
# ===========================================================================
_CACHE: Dict[str, Tuple[float, object]] = {}
CACHE_TTL = 55.0


def cache_get(key: str):
    item = _CACHE.get(key)
    if item and (time.time() - item[0]) < CACHE_TTL:
        return item[1]
    return None


def cache_set(key: str, value):
    _CACHE[key] = (time.time(), value)


# ===========================================================================
# Indicators
# ===========================================================================
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    return (100 - (100 / (1 + rs))).bfill()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def slope(series: pd.Series, lookback: int = 20) -> float:
    if len(series) < lookback + 1:
        return 0.0
    a = float(series.iloc[-1]); b = float(series.iloc[-lookback - 1])
    return 0.0 if b == 0 else (a - b) / b


def zscore_last(series: pd.Series, lookback: int = 100) -> float:
    if len(series) < lookback:
        lookback = max(20, len(series))
    x = series.tail(lookback)
    mu = float(x.mean()); sd = float(x.std(ddof=0) or 1e-9)
    return float((series.iloc[-1] - mu) / sd)


def percentile_rank(series: pd.Series, value: float, lookback: int = 100) -> float:
    """Xếp hạng phần trăm của 'value' trong 'lookback' giá trị gần nhất (0..1)."""
    x = series.tail(lookback).dropna().values
    if len(x) < 10:
        return 0.5
    return float((x <= value).mean())


# ---- ADX / DMI [#4] ----
def adx(df: pd.DataFrame, period: int = 14) -> Tuple[float, float, float]:
    """(ADX, +DI, -DI) mới nhất. ADX thấp → sideway dù EMA trông có vẻ trend."""
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff(); down = -low.diff()
    plus_dm = (((up > down) & (up > 0)) * up).fillna(0.0)
    minus_dm = (((down > up) & (down > 0)) * down).fillna(0.0)
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1 / period, adjust=False).mean() + 1e-12
    pdi = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_
    mdi = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_
    dx = 100 * (pdi - mdi).abs() / ((pdi + mdi).replace(0, np.nan))
    adx_ = dx.ewm(alpha=1 / period, adjust=False).mean()
    return (float(adx_.iloc[-1] if adx_.iloc[-1] == adx_.iloc[-1] else 0.0),
            float(pdi.iloc[-1] or 0.0), float(mdi.iloc[-1] or 0.0))


# ---- Bollinger Band Width [#5] ----
def bb_width_series(close: pd.Series, period: int = 20, mult: float = 2.0) -> pd.Series:
    ma = close.rolling(period).mean(); sd = close.rolling(period).std(ddof=0)
    return (((ma + mult * sd) - (ma - mult * sd)) / (ma + 1e-12))


# ---- Relative Volume [#8] ----
def rvol(volume: pd.Series, lookback: int = 20) -> float:
    v = volume.tail(lookback + 1)
    if len(v) < 5:
        return 1.0
    base = float(v.iloc[:-1].mean()) or 1e-9
    return float(v.iloc[-1] / base)


# ---- Relative strength vs BTC [#10] ----
def relative_strength_vs_btc(sym_close: pd.Series, btc_closes: List[float], window: int = 60) -> float:
    """RS = (lợi nhuận tích luỹ coin) - (BTC) trong 'window' nến. >0: coin khoẻ hơn BTC."""
    if not btc_closes or len(btc_closes) < 10:
        return 0.0
    b = pd.Series(btc_closes, dtype=float)
    n = min(len(b), len(sym_close), window + 1)
    if n < 10:
        return 0.0
    a = sym_close.tail(n); b = b.tail(n)
    return float((a.iloc[-1] / a.iloc[0] - 1) - (b.iloc[-1] / b.iloc[0] - 1))


# ---- Liquidity sweep / stop-hunt [#7] ----
def liquidity_sweep(df: pd.DataFrame, lookback: int = 40) -> str:
    """Nến gần nhất QUÉT THỦNG swing gần rồi ĐÓNG ngược lại = quét thanh khoản."""
    d = df.tail(lookback)
    if len(d) < 8:
        return "None"
    highs = d["high"].values; lows = d["low"].values; close = d["close"].values
    prior_high = float(np.max(highs[:-1])); prior_low = float(np.min(lows[:-1]))
    last_h, last_l, last_c = float(highs[-1]), float(lows[-1]), float(close[-1])
    if last_h > prior_high and last_c < prior_high:
        return "Bearish sweep"
    if last_l < prior_low and last_c > prior_low:
        return "Bullish sweep"
    return "None"


# ---- Breakout state: break vs break+retest [#6] ----
def breakout_state(df: pd.DataFrame, level: float, zone: float) -> str:
    if not level or level <= 0:
        return "none"
    d = df.tail(8); close = d["close"].values; low = d["low"].values; high = d["high"].values
    last = float(close[-1])
    if any(c > level + zone for c in close) and last > level:
        if any(low[i] <= level + zone for i in range(1, len(low))):
            return "break_retest_up"
        return "break_up"
    if any(c < level - zone for c in close) and last < level:
        if any(high[i] >= level - zone for i in range(1, len(high))):
            return "break_retest_down"
        return "break_down"
    return "none"


# ---- SR quality: touches + age [#3] ----
def annotate_level_quality(levels: List["Level"], df: pd.DataFrame, zone: float) -> List["Level"]:
    high = df["high"].values; low = df["low"].values; n = len(df)
    for lv in levels:
        touches = 0; first = None
        for i in range(n):
            if low[i] - zone <= lv.price <= high[i] + zone:
                touches += 1
                if first is None:
                    first = i
        lv.touches = max(1, touches)
        lv.age = (n - first) if first is not None else 0
        # mức được test nhiều + đủ trưởng thành thì "khoẻ" hơn (bão hoà để tránh thổi phồng)
        lv.score *= (1.0 + 0.12 * min(lv.touches - 1, 5)) * (1.0 + 0.08 * min(lv.age / 40.0, 1.0))
    return levels


# ---- Pivot-based divergence [#4] ----
def find_pivots(values: np.ndarray, left: int = 3, right: int = 3) -> List[Tuple[int, float, str]]:
    """Trả về danh sách (idx, giá trị, 'H'/'L') cho các đỉnh/đáy ĐÃ xác nhận
    (có đủ 'right' nến sau -> không repaint)."""
    piv = []
    n = len(values)
    for i in range(left, n - right):
        w = values[i - left:i + right + 1]
        c = values[i]
        if c == w.max() and (w == c).sum() == 1:
            piv.append((i, float(c), "H"))
        elif c == w.min() and (w == c).sum() == 1:
            piv.append((i, float(c), "L"))
    return piv


def pivot_divergence(close: pd.Series, rsi_series: pd.Series,
                     left: int = 3, right: int = 3, lookback: int = 80) -> str:
    c = close.tail(lookback).reset_index(drop=True).values
    r = rsi_series.tail(lookback).reset_index(drop=True).values
    if len(c) < left + right + 5:
        return "N/A"
    piv = find_pivots(c, left, right)
    highs = [(i, v) for i, v, k in piv if k == "H"]
    lows = [(i, v) for i, v, k in piv if k == "L"]
    if len(highs) >= 2:
        (i1, p1), (i2, p2) = highs[-2], highs[-1]
        if p2 > p1 and r[i2] < r[i1]:
            return "Bearish divergence"
    if len(lows) >= 2:
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if p2 < p1 and r[i2] > r[i1]:
            return "Bullish divergence"
    return "No clear divergence"


# ===========================================================================
# Market Data Fetchers
# ===========================================================================
def fetch_spot_mid_price(symbol: str, exchange: str = "binance") -> float:
    ex = normalize_exchange(exchange); sym = normalize_symbol(symbol)
    if ex == "binance":
        j = http_get_json(f"{BINANCE_SPOT}/api/v3/ticker/bookTicker", {"symbol": sym})
        return (float(j["bidPrice"]) + float(j["askPrice"])) / 2.0
    if ex == "bybit":
        j = http_get_json(f"{BYBIT_SPOT}/v5/market/tickers", {"category": "spot", "symbol": sym})
        items = (j.get("result", {}) or {}).get("list", [])
        if not items:
            raise ValueError(f"Bybit: symbol not found: {sym}")
        it = items[0]
        bid, ask = float(it.get("bid1Price") or 0), float(it.get("ask1Price") or 0)
        if bid > 0 and ask > 0: return (bid + ask) / 2.0
        last = float(it.get("lastPrice") or 0)
        if last > 0: return last
        raise ValueError(f"Bybit: cannot infer price for {sym}")
    if ex == "mexc":
        j = http_get_json(f"{MEXC_SPOT}/api/v3/ticker/24hr", {"symbol": sym})
        bid, ask = float(j.get("bidPrice") or 0), float(j.get("askPrice") or 0)
        if bid > 0 and ask > 0: return (bid + ask) / 2.0
        last = float(j.get("lastPrice") or 0)
        if last > 0: return last
        raise ValueError(f"MEXC: cannot infer price for {sym}")
    raise ValueError(f"Exchange '{exchange}' not supported.")


def fetch_klines(symbol: str, interval: str, limit: int = 500,
                 exchange: str = "binance", drop_unclosed: bool = True) -> pd.DataFrame:
    ex = normalize_exchange(exchange); sym = normalize_symbol(symbol)
    if ex == "binance":
        data = http_get_json(f"{BINANCE_SPOT}/api/v3/klines",
                             {"symbol": sym, "interval": interval, "limit": limit})
        cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                "quote_asset_volume", "num_trades", "taker_buy_base", "taker_buy_quote", "ignore"]
        df = pd.DataFrame(data, columns=cols)
    elif ex == "mexc":
        data = http_get_json(f"{MEXC_SPOT}/api/v3/klines",
                             {"symbol": sym, "interval": interval, "limit": limit})
        cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_asset_volume"]
        df = pd.DataFrame(data, columns=cols)
        for c in ("num_trades", "taker_buy_base", "taker_buy_quote", "ignore"):
            df[c] = np.nan
    elif ex == "bybit":
        j = http_get_json(f"{BYBIT_SPOT}/v5/market/kline",
                          {"category": "spot", "symbol": sym, "interval": interval,
                           "limit": min(int(limit), 1000)})
        lst = (j.get("result", {}) or {}).get("list", [])
        if not lst:
            raise ValueError(f"Bybit: kline empty for {sym} interval={interval}")
        df = pd.DataFrame(lst, columns=["open_time", "open", "high", "low", "close", "volume", "turnover"])
        df["open_time"] = df["open_time"].astype(np.int64)
        df = df.sort_values("open_time").reset_index(drop=True)
        df["close_time"] = df["open_time"] + 1
        df["quote_asset_volume"] = df["turnover"].astype(float)
        for c in ("num_trades", "taker_buy_base", "taker_buy_quote", "ignore"):
            df[c] = np.nan
    else:
        raise ValueError(f"Exchange '{exchange}' not supported.")
    for c in ["open", "high", "low", "close", "volume", "quote_asset_volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
    if drop_unclosed and len(df) > 1:
        df = df.iloc[:-1].reset_index(drop=True)
    return df


# ===========================================================================
# Dataclasses
# ===========================================================================
@dataclass
class Level:
    price: float
    score: float
    desc: str
    kind: str = "swing"   # swing | vp_poc | vp_vah | vp_val
    touches: int = 1      # [#3] số lần giá test mức này
    age: int = 0          # [#3] tuổi (bar kể từ lần đầu chạm)


@dataclass
class RiskConfig:
    risk_pct: float = 0.01
    max_margin_pct: float = 0.40
    sl_min_pct: float = 0.006
    sl_max_pct: float = 0.020
    min_rr: float = MIN_RR
    use_ev_gate: bool = USE_EV_GATE
    vol_target_pct: float = VOL_TARGET_PCT
    kelly_fraction: float = KELLY_FRACTION


@dataclass
class MarketState:
    exchange: str
    symbol: str
    price: float
    tick: float
    base_tf: str
    confirm_tf: str
    rsi_base: float
    rsi_confirm: float
    ema20_base: float
    ema50_base: float
    ema200_confirm: float
    atr_base: float
    atr_pct: float
    swing_high: float
    swing_low: float
    vol_z: float
    trend_slope_confirm: float
    divergence: str
    supports: List[Level]
    resistances: List[Level]
    recent_high: float
    recent_low: float
    zone_width: float = 0.0
    # ---- v6 mới (đều có default để error_state cũ vẫn dựng được) ----
    trend_regime: str = "RANGE"      # TREND_UP | TREND_DOWN | RANGE
    vol_regime: str = "NORMAL"       # COMPRESSION | NORMAL | EXPANSION
    atr_pctl: float = 0.5            # xếp hạng % của ATR% hiện tại
    vp_poc: float = 0.0
    vp_vah: float = 0.0
    vp_val: float = 0.0
    btc_corr: float = float("nan")
    # ---- v7 mới (đều có default để error_state cũ vẫn dựng được) ----
    adx: float = 0.0                 # [#4] sức mạnh xu hướng
    plus_di: float = 0.0
    minus_di: float = 0.0
    bbw_pctl: float = 0.5            # [#5] xếp hạng % Bollinger Band Width
    squeeze: bool = False            # [#5] BBW nén cực thấp
    rvol: float = 1.0                # [#8] relative volume
    rs_btc: float = 0.0              # [#10] relative strength vs BTC
    liq_sweep: str = "None"          # [#7] Bullish/Bearish sweep
    htf_trend: str = ""              # [#9] xu hướng khung cao hơn: UP/DOWN/FLAT
    breakout: str = "none"           # [#6] break / break_retest / none
    df_base: Optional[pd.DataFrame] = field(default=None, repr=False)


@dataclass
class ScoreReport:
    total: int
    parts: Dict[str, int]
    notes: Dict[str, str]


@dataclass
class Setup:
    mode: str
    confidence: int
    lean: str
    lean_score: int
    judgement: str
    score_short: ScoreReport
    score_long: ScoreReport
    zone1: Optional[Tuple[float, float]] = None
    zone2: Optional[Tuple[float, float]] = None
    zone3: Optional[Tuple[float, float]] = None
    entry_mid_1: Optional[float] = None
    entry_mid_2: Optional[float] = None
    entry_mid_3: Optional[float] = None
    sl1: Optional[float] = None
    sl2: Optional[float] = None
    sl3: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    tp3: Optional[float] = None
    invalidation: Optional[str] = None
    rules: Optional[List[str]] = None
    sizing1: Optional[Dict[str, float]] = None
    sizing2: Optional[Dict[str, float]] = None
    sizing3: Optional[Dict[str, float]] = None
    error: Optional[str] = None
    # ---- v6 mới ----
    rr: Optional[float] = None
    ev_r: Optional[float] = None
    p_win: Optional[float] = None
    prob_source: str = "heuristic"   # heuristic | calibrated
    regime: str = ""


# ===========================================================================
# Helpers
# ===========================================================================
def recent_swing_high(df: pd.DataFrame, lookback: int = 120) -> float:
    return float(df["high"].tail(lookback).max())


def recent_swing_low(df: pd.DataFrame, lookback: int = 120) -> float:
    return float(df["low"].tail(lookback).min())


def pct(x: float) -> str:
    return f"{x*100:.2f}%"


def infer_tick_size(price: float) -> float:
    if price >= 10000: return 1.0
    if price >= 1000:  return 0.1
    if price >= 100:   return 0.01
    if price >= 10:    return 0.001
    return 0.0001


def fmt_price(p: float, tick: float) -> str:
    if tick >= 1:
        return f"{p:,.0f}"
    decimals = max(0, int(round(-math.log10(tick))))
    return f"{p:,.{decimals}f}"


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def position_size_from_risk(account: float, leverage: float, risk_usdt: float, sl_pct: float) -> Dict[str, float]:
    sl_pct = max(1e-9, sl_pct)
    notional = risk_usdt / sl_pct
    return {"risk_usdt": risk_usdt, "sl_pct": sl_pct, "notional": notional, "margin": notional / leverage}


def tf_thresholds(tf: str) -> Dict[str, float]:
    if tf in ("1m", "5m", "1", "5"):
        return {"ob_base": 78, "ob_conf": 70, "os_base": 28, "os_conf": 40}
    if tf in ("15m", "15"):
        return {"ob_base": 75, "ob_conf": 68, "os_base": 30, "os_conf": 42}
    if tf in ("1h", "4h", "60", "240", "60m"):
        return {"ob_base": 72, "ob_conf": 65, "os_base": 32, "os_conf": 45}
    return {"ob_base": 70, "ob_conf": 62, "os_base": 35, "os_conf": 48}


# ===========================================================================
# Regime detection [#5]
# ===========================================================================
def detect_regime(df: pd.DataFrame, price: float, ema20: float, ema50: float,
                  slope_confirm: float, adx_val: float, bbw_pctl: float) -> Tuple[str, str, float, bool]:
    """Trả về (trend_regime, vol_regime, atr_pctl, squeeze).
    [#4] Trend cần ADX đủ mạnh (không thì EMA "trend" thực ra là sideway).
    [#5] Volatility gộp ATR-percentile VÀ Bollinger Band Width percentile."""
    close = df["close"]
    atr_series = atr(df, 14)
    atr_pct_series = (atr_series / close).replace([np.inf, -np.inf], np.nan)
    cur_atr_pct = float(atr_pct_series.iloc[-1])
    atr_pctl = percentile_rank(atr_pct_series, cur_atr_pct, lookback=100)
    vol_lo = (atr_pctl + bbw_pctl) / 2.0            # [#5] kết hợp 2 thước đo
    if vol_lo < 0.30:
        vol_regime = "COMPRESSION"
    elif vol_lo > 0.70:
        vol_regime = "EXPANSION"
    else:
        vol_regime = "NORMAL"
    squeeze = bbw_pctl < 0.20                        # [#5] nén cực thấp → chờ breakout

    dir_strength = abs(ema20 - ema50) / (float(atr_series.iloc[-1]) + 1e-9)
    trending = adx_val >= 22 and dir_strength > 0.5  # [#4] ADX gate
    if trending and ema20 > ema50 and price > ema50 and slope_confirm > 0:
        trend_regime = "TREND_UP"
    elif trending and ema20 < ema50 and price < ema50 and slope_confirm < 0:
        trend_regime = "TREND_DOWN"
    else:
        trend_regime = "RANGE"
    return trend_regime, vol_regime, atr_pctl, squeeze


# ===========================================================================
# Volume Profile [#10]
# ===========================================================================
def volume_profile(df: pd.DataFrame, bins: int = 24, lookback: int = 150) -> Dict:
    d = df.tail(lookback)
    if len(d) < 20:
        return {"poc": 0.0, "vah": 0.0, "val": 0.0, "error": "not enough bars"}
    typical = (d["high"] + d["low"] + d["close"]) / 3.0
    vol = d["quote_asset_volume"].values
    lo, hi = float(d["low"].min()), float(d["high"].max())
    if hi <= lo:
        return {"poc": 0.0, "vah": 0.0, "val": 0.0, "error": "flat range"}
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    idx = np.clip(np.digitize(typical.values, edges) - 1, 0, bins - 1)
    hist = np.zeros(bins)
    for k, v in zip(idx, vol):
        hist[k] += v
    total = hist.sum() or 1e-9
    poc = float(centers[int(hist.argmax())])
    # value area 70%: mở rộng quanh POC theo cột volume lớn dần
    order = np.argsort(hist)[::-1]
    chosen, acc = set(), 0.0
    for b in order:
        chosen.add(int(b)); acc += hist[b]
        if acc / total >= 0.70:
            break
    sel = sorted(chosen)
    vah = float(centers[sel[-1]]); val = float(centers[sel[0]])
    return {"poc": poc, "vah": max(vah, val), "val": min(vah, val), "error": None}


# ===========================================================================
# Support/Resistance (swing/wick/volume + volume profile)
# ===========================================================================
def find_support_resistance_levels(df: pd.DataFrame, num_bars: int = 120) -> Dict:
    try:
        df = df.tail(num_bars).copy()
        high, low = df["high"].values, df["low"].values
        open_, close = df["open"].values, df["close"].values
        volume = df["quote_asset_volume"].values
        current_price = float(close[-1])
        atr_val = float(atr(df, 14).iloc[-1])
        zone_width = atr_val * 0.8

        swing_highs, swing_lows = [], []
        for i in range(2, len(df) - 2):
            if high[i] > high[i-1] and high[i] > high[i-2] and high[i] > high[i+1] and high[i] > high[i+2]:
                swing_highs.append((i, high[i]))
            if low[i] < low[i-1] and low[i] < low[i-2] and low[i] < low[i+1] and low[i] < low[i+2]:
                swing_lows.append((i, low[i]))

        vol_mean = volume[-50:].mean(); vol_std = volume[-50:].std() + 1e-9

        def reaction_score(idx, is_res=True):
            body = abs(close[idx] - open_[idx])
            uw = high[idx] - max(open_[idx], close[idx])
            lw = min(open_[idx], close[idx]) - low[idx]
            wick = uw if is_res else lw
            return wick / (body + 1e-9) + max(0.0, (volume[idx] - vol_mean) / vol_std)

        def fake_breakout(idx, level, is_res=True):
            if is_res:
                return high[idx] > level + zone_width and close[idx] < level
            return low[idx] < level - zone_width and close[idx] > level

        resistances: List[Level] = []
        supports: List[Level] = []
        for idx, h in swing_highs:
            if h <= current_price: continue
            if np.sum(close[-30:] > h + atr_val * 0.2) > 0: continue
            sc = reaction_score(idx, True); label = ""
            if fake_breakout(idx, h, True): sc *= 1.5; label = "FAKE BREAKOUT"
            resistances.append(Level(h, sc, label, "swing"))
        for idx, l in swing_lows:
            if l >= current_price: continue
            if np.sum(close[-30:] < l - atr_val * 0.2) > 0: continue
            sc = reaction_score(idx, False); label = ""
            if fake_breakout(idx, l, False): sc *= 1.5; label = "FAKE BREAKOUT"
            supports.append(Level(l, sc, label, "swing"))

        # ---- Gộp Volume Profile [#10] ----
        vp = volume_profile(df, bins=24, lookback=min(150, len(df)))
        vp_poc = vp.get("poc", 0.0); vp_vah = vp.get("vah", 0.0); vp_val = vp.get("val", 0.0)

        def add_vp(levelprice, kind, tag):
            if levelprice <= 0: return
            if levelprice > current_price:
                if not any(abs(levelprice - r.price) < zone_width for r in resistances):
                    resistances.append(Level(levelprice, 2.5, tag, kind))
            elif levelprice < current_price:
                if not any(abs(levelprice - s.price) < zone_width for s in supports):
                    supports.append(Level(levelprice, 2.5, tag, kind))

        add_vp(vp_poc, "vp_poc", "POC (giá giao dịch nhiều nhất)")
        add_vp(vp_vah, "vp_vah", "VAH (biên trên vùng giá trị)")
        add_vp(vp_val, "vp_val", "VAL (biên dưới vùng giá trị)")

        annotate_level_quality(resistances, df, zone_width)   # [#3] touches + age
        annotate_level_quality(supports, df, zone_width)
        resistances.sort(key=lambda lv: lv.score, reverse=True)
        supports.sort(key=lambda lv: lv.score, reverse=True)
        return {"supports": supports[:4], "resistances": resistances[:4],
                "zone_width": zone_width, "current_price": current_price,
                "recent_high": float(max(high)), "recent_low": float(min(low)),
                "vp_poc": vp_poc, "vp_vah": vp_vah, "vp_val": vp_val, "error": None}
    except Exception as e:
        return {"supports": [], "resistances": [], "zone_width": 0.0, "current_price": 0,
                "recent_high": 0, "recent_low": 0, "vp_poc": 0, "vp_vah": 0, "vp_val": 0,
                "error": str(e)[:80]}


def nearest_below(levels: List[Level], price: float) -> Optional[Level]:
    below = [lv for lv in levels if lv.price < price]
    return min(below, key=lambda lv: price - lv.price) if below else None


def nearest_above(levels: List[Level], price: float) -> Optional[Level]:
    above = [lv for lv in levels if lv.price > price]
    return min(above, key=lambda lv: lv.price - price) if above else None


def sorted_by_distance(levels: List[Level], price: float) -> List[Level]:
    return sorted(levels, key=lambda lv: abs(lv.price - price))


# ===========================================================================
# BTC trend + dominance + rolling correlation [#8]
# ===========================================================================
ALT_BASKET = ["ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT"]


def get_btc_trend(exchange: str = "binance") -> Dict:
    ex = normalize_exchange(exchange)
    cached = cache_get(f"btc_trend:{ex}")
    if cached is not None:
        return cached
    try:
        price = fetch_spot_mid_price("BTCUSDT", ex)
        df = fetch_klines("BTCUSDT", map_interval(ex, "4h"), limit=120, exchange=ex)
        close = df["close"].astype(float)
        rsi_btc = float(rsi(close, 14).iloc[-1])
        ema20 = float(ema(close, 20).iloc[-1]); ema50 = float(ema(close, 50).iloc[-1])
        if price > ema20 > ema50: trend, score = "STRONG_BULL", 1.0
        elif price > ema20 and ema20 > ema50 * 0.995: trend, score = "MILD_BULL", 0.7
        elif price < ema20 < ema50: trend, score = "STRONG_BEAR", -1.0
        elif price < ema20 and ema20 < ema50 * 1.005: trend, score = "MILD_BEAR", -0.7
        else: trend, score = "NEUTRAL", 0.0
        out = {"trend": trend, "score": score, "rsi": rsi_btc, "price": price,
               "closes": [float(x) for x in close.tail(80)], "error": None}
    except Exception as e:
        out = {"trend": "UNKNOWN", "score": 0.0, "rsi": 50.0, "price": 0.0,
               "closes": [], "error": str(e)[:80]}
    cache_set(f"btc_trend:{ex}", out)
    return out


def btc_dominance_proxy(exchange: str = "binance", tf: str = "4h") -> Dict:
    ex = normalize_exchange(exchange)
    cached = cache_get(f"btc_dom:{ex}:{tf}")
    if cached is not None:
        return cached
    try:
        itv = map_interval(ex, tf)
        btc = fetch_klines("BTCUSDT", itv, limit=60, exchange=ex)
        btc_slope = slope(btc["close"], 20)
        alt_slopes = []
        for sym in ALT_BASKET:
            try:
                alt_slopes.append(slope(fetch_klines(sym, itv, limit=60, exchange=ex)["close"], 20))
            except Exception:
                continue
        if not alt_slopes:
            out = {"state": "UNKNOWN", "strength": 0.0, "error": "no alt data"}
        else:
            alt_avg = float(np.mean(alt_slopes)); diff = btc_slope - alt_avg
            strength = max(-1.0, min(1.0, diff / 0.02))
            state = ("BTC_DOMINANCE_UP" if diff > 0.01 else
                     "BTC_DOMINANCE_DOWN" if diff < -0.01 else "BTC_DOMINANCE_FLAT")
            out = {"state": state, "strength": strength, "btc_slope": btc_slope,
                   "alt_slope": alt_avg, "diff": diff, "error": None}
    except Exception as e:
        out = {"state": "UNKNOWN", "strength": 0.0, "error": str(e)[:80]}
    cache_set(f"btc_dom:{ex}:{tf}", out)
    return out


def rolling_corr_with_btc(sym_close: pd.Series, btc_closes: List[float], window: int = 60) -> float:
    """Tương quan log-return giữa coin và BTC (giá trị -1..1). NaN nếu thiếu dữ liệu."""
    if not btc_closes or len(btc_closes) < 20:
        return float("nan")
    b = pd.Series(btc_closes, dtype=float)
    n = min(len(b), len(sym_close), window + 1)
    if n < 20:
        return float("nan")
    a = sym_close.tail(n).reset_index(drop=True)
    b = b.tail(n).reset_index(drop=True)
    ra = np.log(a).diff().dropna(); rb = np.log(b).diff().dropna()
    m = min(len(ra), len(rb))
    if m < 15:
        return float("nan")
    ra, rb = ra.tail(m).values, rb.tail(m).values
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def adjust_for_btc(btc_data: Dict, dom: Dict, symbol: str, mode: str,
                   corr: float = float("nan"), rs: float = 0.0) -> Tuple[int, str]:
    """[#8] Trần ±15 và SCALE theo |corr| (alt ít tương quan → BTC ảnh hưởng ít).
    [#10] RELATIVE STRENGTH: coin khoẻ hơn BTC (rs>0) thì BỚT phạt LONG khi BTC yếu,
    và ngược lại — thay vì cấm LONG một cách tuyệt đối chỉ vì BTC đỏ."""
    if symbol == "BTCUSDT":
        return 0, "BTC self - no adjustment"
    trend = btc_data.get("trend", "UNKNOWN")
    score_btc = float(btc_data.get("score", 0.0)); rsi_btc = float(btc_data.get("rsi", 50.0))
    w = 0.6 if (corr != corr) else clamp(abs(corr), 0.0, 1.0)   # corr!=corr -> NaN
    adj = 0.0
    msg = f"BTC {trend} (corr {'n/a' if corr != corr else f'{corr:.2f}'}, RS {rs*100:+.1f}%)"
    if abs(score_btc) >= 0.7:
        if mode == "LONG":
            adj += (8 * score_btc if score_btc > 0 else 12 * score_btc) * w
        else:
            adj += (-8 * score_btc if score_btc < 0 else -12 * score_btc) * w
    if rsi_btc > 75:
        adj += (5 if mode == "SHORT" else -4) * w
    elif rsi_btc < 25:
        adj += (5 if mode == "LONG" else -4) * w
    dom_state = dom.get("state"); ds = abs(float(dom.get("strength", 0.0))) * w
    if dom_state == "BTC_DOMINANCE_UP" and mode == "LONG": adj -= 8 * ds
    elif dom_state == "BTC_DOMINANCE_DOWN" and mode == "SHORT": adj -= 8 * ds
    elif dom_state == "BTC_DOMINANCE_DOWN" and mode == "LONG": adj += 4 * ds
    elif dom_state == "BTC_DOMINANCE_UP" and mode == "SHORT": adj += 4 * ds
    # [#10] relative-strength offset (không nhân w: RS là đặc tính riêng của coin)
    if abs(rs) > 0.02:
        if mode == "LONG":
            adj += min(9.0, rs * 100 * 0.6) if rs > 0 else max(-7.0, rs * 100 * 0.5)
        else:
            adj += min(9.0, -rs * 100 * 0.6) if rs < 0 else max(-7.0, -rs * 100 * 0.5)
    return int(max(-15, min(15, round(adj)))), msg


# ===========================================================================
# Optional LSTM — ĐÃ VÁ rò rỉ scaler + train lại walk-forward. Mặc định TẮT.
# Ghi chú: feed indicator vào LSTM là thông tin đã nén; muốn ML có edge thật
# nên dùng OHLCV thô/orderflow + backtest. Bật khi bạn đã kiểm chứng.
# ===========================================================================
LSTM_SEQ_LEN = 60
LSTM_HORIZON = 3
LSTM_FEE_BUFFER = 0.001
LSTM_MAX_ADJ = 12
_MODEL_CACHE: Dict[str, tuple] = {}


def _lstm_paths(symbol: str, tf: str) -> Tuple[str, str]:
    key = f"{symbol}_{tf}".replace("/", "").lower()
    return f"lstm_lean_{key}.h5", f"lstm_scaler_{key}.pkl"


def make_lstm_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    feat = pd.DataFrame(index=df.index)
    feat["logret"] = np.log(close).diff().fillna(0.0)
    feat["rsi14"] = rsi(close, 14)
    ema20, ema50 = ema(close, 20), ema(close, 50)
    feat["ema_spread"] = ((ema20 - ema50) / close).replace([np.inf, -np.inf], 0).fillna(0)
    feat["atr_pct"] = (atr(df, 14) / close).replace([np.inf, -np.inf], 0).fillna(0)
    qv = df.get("quote_asset_volume", df["volume"])
    feat["vol_z"] = ((qv - qv.rolling(200).mean()) / (qv.rolling(200).std(ddof=0) + 1e-9)).fillna(0)
    return feat.replace([np.inf, -np.inf], 0).fillna(0)


def _build_lstm_xy(df: pd.DataFrame, seq_len: int, horizon: int, fee: float):
    feat = make_lstm_features(df); close = df["close"].values
    X, y = [], []
    for i in range(seq_len, len(df) - horizon):
        c0, c1 = float(close[i]), float(close[i + horizon])
        if c1 > c0 * (1 + fee): lab = 1
        elif c1 < c0 * (1 - fee): lab = 0
        else: continue
        X.append(feat.iloc[i - seq_len:i].values); y.append(lab)
    if len(X) < 300:
        return None, None
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def _needs_retrain(model_path: str) -> bool:
    if not os.path.exists(model_path):
        return True
    age_h = (time.time() - os.path.getmtime(model_path)) / 3600.0
    return age_h > LSTM_RETRAIN_HOURS


def train_lstm_if_needed(df: pd.DataFrame, symbol: str, tf: str,
                         seq_len: int = LSTM_SEQ_LEN, horizon: int = LSTM_HORIZON):
    model_path, scaler_path = _lstm_paths(symbol, tf)
    if not USE_LSTM_LEAN:
        return
    if not _needs_retrain(model_path):     # walk-forward: train lại theo tuổi model
        return
    try:
        import joblib
        from sklearn.preprocessing import StandardScaler
        import tensorflow as tf_lib
    except Exception:
        return
    X, y = _build_lstm_xy(df, seq_len, horizon, LSTM_FEE_BUFFER)
    if X is None:
        return
    n, t, f = X.shape
    cut = int(n * 0.8)                      # [VÁ RÒ RỈ] chia theo THỜI GIAN trước
    scaler = StandardScaler()
    scaler.fit(X[:cut].reshape(cut * t, f)) # fit CHỈ trên train, không đụng val
    X2 = scaler.transform(X.reshape(n * t, f)).reshape(n, t, f)
    joblib.dump(scaler, scaler_path)
    model = tf_lib.keras.Sequential([
        tf_lib.keras.layers.Input(shape=(t, f)),
        tf_lib.keras.layers.LSTM(64), tf_lib.keras.layers.Dropout(0.2),
        tf_lib.keras.layers.Dense(32, activation="relu"),
        tf_lib.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X2[:cut], y[:cut], validation_data=(X2[cut:], y[cut:]),
              epochs=8, batch_size=64, verbose=0)
    model.save(model_path)
    _MODEL_CACHE.pop(model_path, None)


def lstm_predict_p_up(df: pd.DataFrame, symbol: str, tf: str, seq_len: int = LSTM_SEQ_LEN) -> float:
    if not USE_LSTM_LEAN:
        return 0.5
    train_lstm_if_needed(df, symbol, tf, seq_len=seq_len)
    model_path, scaler_path = _lstm_paths(symbol, tf)
    try:
        import joblib
        import tensorflow as tf_lib
    except Exception:
        return 0.5
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return 0.5
    feat = make_lstm_features(df).tail(seq_len).values.astype(np.float32)
    if feat.shape[0] < seq_len:
        return 0.5
    if model_path not in _MODEL_CACHE:
        _MODEL_CACHE[model_path] = (joblib.load(scaler_path),
                                    tf_lib.keras.models.load_model(model_path))
    scaler, model = _MODEL_CACHE[model_path]
    t, f = feat.shape
    feat2 = scaler.transform(feat.reshape(t, f)).reshape(1, t, f)
    return max(0.0, min(1.0, float(model.predict(feat2, verbose=0)[0][0])))


# ===========================================================================
# Lớp XÁC SUẤT + HIỆU CHỈNH [#1][#13]
#   - Sinh feature = vector các NHÓM điểm (đã trực giao) của bên được chọn.
#   - Nếu có edge_model.pkl (train từ backtest/log) -> trả p_win ĐÃ hiệu chỉnh.
#   - Nếu chưa có -> None (tool dùng heuristic và GHI RÕ "chưa hiệu chỉnh").
# ===========================================================================
FACTOR_KEYS = ["Momentum", "Location", "TrendAlign", "Confirmation", "VolContext", "BTC", "LSTM"]


def _features_from_report(rep: ScoreReport) -> List[float]:
    return [float(rep.parts.get(k, 0)) for k in FACTOR_KEYS]


class EdgeModel:
    """Bọc LogisticRegression + hiệu chỉnh isotonic. Chỉ nạp khi có file."""
    def __init__(self, model):
        self.model = model

    @staticmethod
    def load(path: str = EDGE_MODEL_PATH) -> Optional["EdgeModel"]:
        try:
            import joblib
        except Exception:
            return None
        if not os.path.exists(path):
            return None
        try:
            return EdgeModel(joblib.load(path))
        except Exception:
            return None

    def predict_pwin(self, rep: ScoreReport) -> Optional[float]:
        try:
            x = np.array([_features_from_report(rep)], dtype=float)
            return float(clamp(self.model.predict_proba(x)[0][1], 0.0, 1.0))
        except Exception:
            return None


def train_edge_model(csv_path: str, out_path: str = EDGE_MODEL_PATH) -> Optional[str]:
    """Train model xác suất từ CSV có các cột FACTOR_KEYS + cột 'win' (0/1).
    CSV này sinh ra từ backtest (ghi lại điểm nhóm + kết quả) hoặc từ
    signals_log sau khi gán nhãn thắng/thua. Trả về đường dẫn model hoặc None."""
    try:
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception:
        print("Cần scikit-learn + joblib để train edge model.")
        return None
    df = pd.read_csv(csv_path)
    need = FACTOR_KEYS + ["win"]
    if any(c not in df.columns for c in need):
        print(f"CSV thiếu cột. Cần: {need}")
        return None
    X = df[FACTOR_KEYS].astype(float).values
    y = df["win"].astype(int).values
    if len(np.unique(y)) < 2 or len(y) < 100:
        print("Chưa đủ dữ liệu (cần >=100 dòng và cả thắng lẫn thua).")
        return None
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
    clf.fit(X, y)
    joblib.dump(clf, out_path)
    print(f"Đã lưu edge model -> {out_path}")
    return out_path


def factor_report(csv_path: str) -> None:
    """[#11][#12] Từ CSV đã gán nhãn 'win' (0/1), in win-rate & 'lift' của TỪNG nhóm
    điểm: so win-rate khi nhóm đó >0 vs ≤0. Đây là cách biết module nào thực sự
    có giá trị (vd 'Momentum khi >0 thắng 47% còn TrendAlign thắng 66%')."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Không đọc được {csv_path}: {e}"); return
    if "win" not in df.columns:
        print("CSV cần cột 'win' (0/1). Gán nhãn kết quả trade rồi chạy lại."); return
    n = len(df); base = df["win"].mean() * 100
    print(f"\n=== FACTOR REPORT ({csv_path}) — n={n}, base win-rate={base:.1f}% ===")
    print(f"{'Nhóm':<12}{'win khi >0':>14}{'win khi ≤0':>14}{'lift':>9}")
    for k in FACTOR_KEYS:
        if k not in df.columns:
            continue
        pos = df[df[k] > 0]["win"]; neg = df[df[k] <= 0]["win"]
        pr = pos.mean() * 100 if len(pos) else float("nan")
        nr = neg.mean() * 100 if len(neg) else float("nan")
        lift = (pr - nr) if (pr == pr and nr == nr) else float("nan")
        print(f"{k:<12}{pr:>10.1f}%(n{len(pos):>4}){nr:>9.1f}%(n{len(neg):>4}){lift:>+8.1f}")
    print("Gợi ý: nhóm có lift thấp/âm nên giảm trọng số; cao nên giữ. "
          "Khi đủ dữ liệu, train_edge_model() sẽ tự học trọng số này.\n")


def expected_value_r(p_win: float, rr: float, cost_r: float = 0.1) -> float:
    """EV theo đơn vị R: thắng +rr, thua -1, trừ chi phí."""
    return p_win * rr - (1 - p_win) * 1.0 - cost_r


def heuristic_pwin(score: int) -> float:
    """Ước lượng THÔ p_win từ điểm heuristic (CHƯA hiệu chỉnh, chỉ để hiển thị/
    cổng EV tuỳ chọn). Đừng tin tuyệt đối — hãy chạy backtest để calibrate."""
    return float(clamp(0.40 + (score - 55) / 100.0 * 0.7, 0.30, 0.72))


# ===========================================================================
# Build Market State (tách phần THUẦN để backtest tái dùng được)
# ===========================================================================
def compute_market_state(df_base: pd.DataFrame, df_conf: pd.DataFrame, price: float,
                         symbol: str, base_tf: str, confirm_tf: str, exchange: str,
                         btc_closes: Optional[List[float]] = None,
                         df_htf: Optional[pd.DataFrame] = None) -> MarketState:
    close_b, close_c = df_base["close"], df_conf["close"]
    rsi_b_series = rsi(close_b, 14)
    ema20_b = float(ema(close_b, 20).iloc[-1]); ema50_b = float(ema(close_b, 50).iloc[-1])
    ema50_c = ema(close_c, 50)
    slope_c = slope(ema50_c, lookback=min(48, max(2, len(ema50_c) - 2)))
    atr_b = float(atr(df_base, 14).iloc[-1])
    # ---- chỉ báo v7 ----
    adx_v, pdi, mdi = adx(df_base, 14)                                   # [#4]
    bbw = bb_width_series(close_b, 20, 2.0)
    bbw_last = float(bbw.iloc[-1]) if bbw.notna().any() else 0.0
    bbw_pctl = percentile_rank(bbw, bbw_last, lookback=120)              # [#5]
    rv = rvol(df_base["quote_asset_volume"], 20)                        # [#8]
    rs = relative_strength_vs_btc(close_b, btc_closes or [], 60) if symbol != "BTCUSDT" else 0.0  # [#10]
    sweep = liquidity_sweep(df_base, 40)                               # [#7]
    sr = find_support_resistance_levels(df_base, num_bars=100)
    trend_regime, vol_regime, atr_pctl, squeeze = detect_regime(
        df_base, price, ema20_b, ema50_b, slope_c, adx_v, bbw_pctl)
    corr = rolling_corr_with_btc(close_b, btc_closes or [], window=60) if symbol != "BTCUSDT" else float("nan")
    # [#9] higher-timeframe bias
    htf_trend = ""
    if df_htf is not None and len(df_htf) > 55:
        hc = df_htf["close"]
        he20 = float(ema(hc, 20).iloc[-1]); he50 = float(ema(hc, 50).iloc[-1]); hp = float(hc.iloc[-1])
        htf_trend = "UP" if hp > he20 > he50 else "DOWN" if hp < he20 < he50 else "FLAT"
    # [#6] breakout state đối với mức gần nhất
    zone = sr.get("zone_width", 0.0)
    nr = nearest_above(sr["resistances"], price); ns = nearest_below(sr["supports"], price)
    bo = "none"
    if nr:
        bo = breakout_state(df_base, nr.price, zone)
    if bo == "none" and ns:
        bo = breakout_state(df_base, ns.price, zone)

    return MarketState(
        exchange=exchange, symbol=symbol, price=price, tick=infer_tick_size(price),
        base_tf=base_tf, confirm_tf=confirm_tf,
        rsi_base=float(rsi_b_series.iloc[-1]), rsi_confirm=float(rsi(close_c, 14).iloc[-1]),
        ema20_base=ema20_b, ema50_base=ema50_b,
        ema200_confirm=float(ema(close_c, 200).iloc[-1]),
        atr_base=atr_b, atr_pct=atr_b / price,
        swing_high=recent_swing_high(df_base, 120), swing_low=recent_swing_low(df_base, 120),
        vol_z=zscore_last(df_base["quote_asset_volume"], 200),
        trend_slope_confirm=slope_c,
        divergence=pivot_divergence(close_b, rsi_b_series, lookback=80),
        supports=sr["supports"], resistances=sr["resistances"],
        recent_high=sr["recent_high"], recent_low=sr["recent_low"],
        zone_width=sr.get("zone_width", 0.0),
        trend_regime=trend_regime, vol_regime=vol_regime, atr_pctl=atr_pctl,
        vp_poc=sr.get("vp_poc", 0.0), vp_vah=sr.get("vp_vah", 0.0), vp_val=sr.get("vp_val", 0.0),
        btc_corr=corr,
        adx=adx_v, plus_di=pdi, minus_di=mdi, bbw_pctl=bbw_pctl, squeeze=squeeze,
        rvol=rv, rs_btc=rs, liq_sweep=sweep, htf_trend=htf_trend, breakout=bo,
        df_base=df_base,
    )


def build_market_state(symbol: str, base_tf: str, confirm_tf: str, limit: int = 500,
                       exchange: str = "binance", btc_closes: Optional[List[float]] = None) -> MarketState:
    ex = normalize_exchange(exchange); symbol = normalize_symbol(symbol)
    price = fetch_spot_mid_price(symbol, exchange=ex)
    df_base = fetch_klines(symbol, map_interval(ex, base_tf), limit=limit, exchange=ex)
    df_conf = fetch_klines(symbol, map_interval(ex, confirm_tf), limit=limit, exchange=ex)
    df_htf = None                                   # [#9] khung cao hơn một bậc
    htf = higher_tf(confirm_tf)
    if htf:
        try:
            df_htf = fetch_klines(symbol, map_interval(ex, htf), limit=200, exchange=ex)
        except Exception:
            df_htf = None
    return compute_market_state(df_base, df_conf, price, symbol, base_tf, confirm_tf, ex, btc_closes, df_htf)


# ===========================================================================
# SCORING viết lại — nhóm TRỰC GIAO, chặn trần [#2][#3]
# ===========================================================================
def _score_side(state: MarketState, side: str) -> ScoreReport:
    """side = 'LONG' | 'SHORT'. Mỗi nhóm bị chặn trần, KHÔNG đếm trùng."""
    th = tf_thresholds(state.base_tf)
    parts: Dict[str, int] = {}; notes: Dict[str, str] = {}
    is_long = side == "LONG"

    # 1) MOMENTUM (RSI) — trần 20 (trước tối đa 50). Bị KHOÁ theo regime [#3].
    if is_long:
        b = state.rsi_base; c = state.rsi_confirm
        pb = 12 if b <= th["os_base"]-3 else 9 if b <= th["os_base"] else 5 if b <= th["os_base"]+5 else 0
        pc = 8 if c <= th["os_conf"]-3 else 6 if c <= th["os_conf"] else 3 if c <= th["os_conf"]+5 else 0
    else:
        b = state.rsi_base; c = state.rsi_confirm
        pb = 12 if b >= th["ob_base"]+5 else 9 if b >= th["ob_base"] else 5 if b >= th["ob_base"]-5 else 0
        pc = 8 if c >= th["ob_conf"]+5 else 6 if c >= th["ob_conf"] else 3 if c >= th["ob_conf"]-5 else 0
    mom = pb + pc
    against_trend = (is_long and state.trend_regime == "TREND_DOWN") or \
                    ((not is_long) and state.trend_regime == "TREND_UP")
    knife = ""
    if against_trend:
        if state.vol_regime == "EXPANSION":
            mom = int(round(mom * 0.2)); knife = " [khoá: fade ngược trend lúc volatility bung]"
        else:
            mom = int(round(mom * 0.5)); knife = " [giảm: ngược trend]"
    parts["Momentum"] = int(clamp(mom, 0, 20))
    notes["Momentum"] = f"RSI {state.rsi_base:.0f}/{state.rsi_confirm:.0f} → +{parts['Momentum']}{knife}"

    # 2) LOCATION — sát cấu trúc + CHẤT LƯỢNG mức (touch/age) + sweep. Trần 20 [#3][#7][#10].
    if is_long:
        cands = [abs(state.price - state.ema20_base), abs(state.price - state.ema50_base)]
        lv = nearest_below(state.supports, state.price)
        if lv: cands.append(state.price - lv.price)
    else:
        cands = [abs(state.price - state.ema20_base), abs(state.price - state.swing_high)]
        lv = nearest_above(state.resistances, state.price)
        if lv: cands.append(lv.price - state.price)
    dist = min(cands) / state.price if cands else 1.0
    loc = 14 if dist <= 0.002 else 9 if dist <= 0.004 else 4 if dist <= 0.008 else 1
    qbonus = 0
    at_level = bool(lv and state.price * 0.992 <= lv.price <= state.price * 1.008)
    if at_level:
        qbonus += min(6, (lv.touches - 1) + (2 if lv.kind.startswith("vp") else 0))  # [#3]
    if is_long and state.liq_sweep == "Bullish sweep": qbonus += 2                    # [#7]
    if (not is_long) and state.liq_sweep == "Bearish sweep": qbonus += 2
    loc = int(clamp(loc + qbonus, 0, 20))
    tinfo = f", mức touch{lv.touches}/age{lv.age}" if (lv and at_level) else ""
    parts["Location"] = loc
    notes["Location"] = f"cách cấu trúc {pct(dist)}{tinfo} → +{loc}"

    # 3) TREND ALIGNMENT — EMA + slope + ADX + HTF. Trần ±22 [#2][#4][#9].
    p, e20, e50, sl = state.price, state.ema20_base, state.ema50_base, state.trend_slope_confirm
    struct = (10 if p > e20 > e50 else 5 if p > e50 else -12 if p < e20 < e50 else -3) if is_long \
        else (10 if p < e20 < e50 else 5 if p < e50 else -12 if p > e20 > e50 else -3)
    slp = (6 if sl > 0.005 else -6 if sl < -0.005 else 0) if is_long \
        else (6 if sl < -0.005 else -6 if sl > 0.005 else 0)
    adxb = 0                                                        # [#4] ADX
    if state.adx >= 22:
        if (is_long and state.plus_di > state.minus_di) or ((not is_long) and state.minus_di > state.plus_di):
            adxb = 4
        else:
            adxb = -3
    elif state.adx < 15:
        struct = int(struct * 0.5)          # EMA "trend" nhưng ADX yếu → coi như sideway
    htfb = 0                                                        # [#9] khung cao hơn
    if state.htf_trend == "UP": htfb = 3 if is_long else -3
    elif state.htf_trend == "DOWN": htfb = 3 if not is_long else -3
    ta = int(clamp(struct + slp + adxb + htfb, -22, 22))
    parts["TrendAlign"] = ta
    notes["TrendAlign"] = f"{state.trend_regime}, ADX {state.adx:.0f}, HTF {state.htf_trend or '-'} → {ta:+d}"

    # 4) CONFIRMATION — divergence + liquidity sweep + break/retest. Trần ±14 [#4][#6][#7].
    conf = 0; cn = []
    if is_long:
        if state.divergence == "Bullish divergence": conf += 8; cn.append("bull div")
        elif state.divergence == "Bearish divergence": conf -= 6; cn.append("bear div")
        if state.liq_sweep == "Bullish sweep": conf += 6; cn.append("bull sweep")
        if state.breakout in ("break_retest_up", "break_up"):
            conf += 4 if "retest" in state.breakout else 2; cn.append(state.breakout)
        elif state.breakout in ("break_retest_down", "break_down"): conf -= 3; cn.append(state.breakout)
    else:
        if state.divergence == "Bearish divergence": conf += 8; cn.append("bear div")
        elif state.divergence == "Bullish divergence": conf -= 6; cn.append("bull div")
        if state.liq_sweep == "Bearish sweep": conf += 6; cn.append("bear sweep")
        if state.breakout in ("break_retest_down", "break_down"):
            conf += 4 if "retest" in state.breakout else 2; cn.append(state.breakout)
        elif state.breakout in ("break_retest_up", "break_up"): conf -= 3; cn.append(state.breakout)
    conf = int(clamp(conf, -14, 14))
    parts["Confirmation"] = conf
    notes["Confirmation"] = f"{', '.join(cn) or 'none'} → {conf:+d}"

    # 5) VOLATILITY CONTEXT — BBW squeeze + RVOL + effort/result. Trần ±10 [#5][#8].
    vc = 0; vn = []
    if state.squeeze: vc += 2; vn.append("squeeze")
    if state.vol_regime == "COMPRESSION": vc += 2
    elif state.vol_regime == "EXPANSION":
        vc += 4 if not against_trend else -6; vn.append("expansion")
    if state.rvol >= 1.8:
        vc += 3 if not against_trend else -2; vn.append(f"RVOL {state.rvol:.1f}")
    # [#8] effort vs result: RVOL cao nhưng thân nến nhỏ → hấp thụ/phân phối
    if state.df_base is not None and len(state.df_base) > 2 and state.rvol >= 1.8:
        last = state.df_base.iloc[-1]
        body = abs(float(last["close"]) - float(last["open"]))
        rng = (float(last["high"]) - float(last["low"])) + 1e-9
        if body / rng < 0.35:
            vc -= 2; vn.append("effort≠result")
    vc = int(clamp(vc, -10, 10))
    parts["VolContext"] = vc
    notes["VolContext"] = f"{', '.join(vn) or state.vol_regime} (ATR pctl {state.atr_pctl:.2f}, BBW pctl {state.bbw_pctl:.2f}) → {vc:+d}"

    total = int(clamp(sum(parts.values()), 0, 100))
    return ScoreReport(total=total, parts=parts, notes=notes)


def choose_mode(short_rep: ScoreReport, long_rep: ScoreReport, state: Optional[MarketState] = None,
                min_conf: int = 55, min_gap: int = 7) -> Tuple[str, str, int]:
    """[#2] Edge KHÔNG chỉ là khoảng cách điểm: nếu nhiều nhóm ĐỒNG THUẬN
    (location/confirmation/volatility/trend/momentum) thì HẠ ngưỡng — để không
    bỏ lỡ setup 52/49 nhưng đang bật khỏi support mạnh + volume + BTC ủng hộ."""
    sc, lc = short_rep.total, long_rep.total
    if sc > lc + 3: lean, gap = "lean SHORT", sc - lc
    elif lc > sc + 3: lean, gap = "lean LONG", lc - sc
    else: lean, gap = "neutral", abs(sc - lc)
    lead_rep = long_rep if lc >= sc else short_rep
    p = lead_rep.parts
    confluence = ((p.get("Location", 0) >= 12) + (p.get("Confirmation", 0) >= 6) +
                  (p.get("VolContext", 0) >= 3) + (p.get("TrendAlign", 0) >= 8) +
                  (p.get("Momentum", 0) >= 9))
    eff_conf, eff_gap = min_conf, min_gap
    if confluence >= 3:                                   # [#2] confluence override
        eff_conf, eff_gap = min_conf - 8, max(3, min_gap - 3)
    if max(sc, lc) < eff_conf:
        return "NO_TRADE", lean, gap
    if sc >= lc + eff_gap:
        return "SHORT", lean, gap
    if lc >= sc + eff_gap:
        return "LONG", lean, gap
    return "NO_TRADE", lean, gap


# ===========================================================================
# Build Setup — thêm regime gate + RR filter + EV + xác suất
# ===========================================================================
_EDGE_MODEL: Optional[EdgeModel] = EdgeModel.load()   # nạp 1 lần nếu có file


def _apply_sizing(account, leverage, risk_usdt, sl_pct, state: MarketState,
                  risk_cfg: RiskConfig, p_win: Optional[float], rr: Optional[float]):
    """Sizing theo risk cố định + tuỳ chọn vol-target và fractional Kelly [#7]."""
    scale = 1.0
    if risk_cfg.vol_target_pct and state.atr_pct > 0:
        scale *= clamp(risk_cfg.vol_target_pct / state.atr_pct, 0.3, 2.0)
    if risk_cfg.kelly_fraction and p_win is not None and rr and rr > 0:
        kelly = max(0.0, (p_win * (rr + 1) - 1) / rr)   # f* của Kelly
        scale *= clamp(risk_cfg.kelly_fraction * kelly / max(risk_cfg.risk_pct, 1e-9), 0.2, 2.0)
    return position_size_from_risk(account, leverage, risk_usdt * scale, sl_pct)


def build_setup(state: MarketState, account: float, leverage: float,
                risk_cfg: RiskConfig, btc_data: Dict, dom: Dict) -> Setup:
    short_rep = _score_side(state, "SHORT")
    long_rep = _score_side(state, "LONG")

    # BTC theo tương quan [#8] + relative strength [#10]
    corr = state.btc_corr; rs = state.rs_btc
    s_adj, s_msg = adjust_for_btc(btc_data, dom, state.symbol, "SHORT", corr, rs)
    l_adj, l_msg = adjust_for_btc(btc_data, dom, state.symbol, "LONG", corr, rs)
    short_rep.parts["BTC"] = s_adj; long_rep.parts["BTC"] = l_adj
    short_rep.notes["BTC"] = f"{s_msg} → {s_adj:+d}"; long_rep.notes["BTC"] = f"{l_msg} → {l_adj:+d}"
    short_rep.total = int(clamp(short_rep.total + s_adj, 0, 100))
    long_rep.total = int(clamp(long_rep.total + l_adj, 0, 100))

    # LSTM (mặc định tắt) — chỉ là 1 feature phụ, trần nhỏ
    p_up = 0.5
    if USE_LSTM_LEAN and state.df_base is not None:
        try:
            p_up = lstm_predict_p_up(state.df_base, state.symbol, state.base_tf)
            bias = (p_up - 0.5) * 2.0
            adj = 0 if abs(bias) < 0.10 else int(round(LSTM_MAX_ADJ * bias))
        except Exception:
            adj = 0
        long_rep.parts["LSTM"] = adj; short_rep.parts["LSTM"] = -adj
        long_rep.total = int(clamp(long_rep.total + adj, 0, 100))
        short_rep.total = int(clamp(short_rep.total - adj, 0, 100))
        long_rep.notes["LSTM"] = f"p_up={p_up:.2f} → {adj:+d}"
        short_rep.notes["LSTM"] = f"p_up={p_up:.2f} → {-adj:+d}"
    else:
        long_rep.parts.setdefault("LSTM", 0); short_rep.parts.setdefault("LSTM", 0)
        long_rep.notes.setdefault("LSTM", "tắt"); short_rep.notes.setdefault("LSTM", "tắt")

    mode, lean, gap = choose_mode(short_rep, long_rep, state)
    regime_txt = f"{state.trend_regime} / vol {state.vol_regime}"

    # xác suất thắng + nguồn
    chosen_rep = long_rep if mode == "LONG" else short_rep if mode == "SHORT" else \
        (long_rep if long_rep.total >= short_rep.total else short_rep)
    conf = chosen_rep.total
    # [#1] LUÔN có p_win để hiển thị pipeline score→p_win→EV→trade.
    #      Có model → xác suất ĐÃ hiệu chỉnh; chưa có → heuristic (ghi rõ "chưa hiệu chỉnh").
    p_cal = _EDGE_MODEL.predict_pwin(chosen_rep) if _EDGE_MODEL else None
    prob_source = "calibrated" if p_cal is not None else "heuristic (chưa hiệu chỉnh)"
    p_win = p_cal if p_cal is not None else heuristic_pwin(conf)

    th = tf_thresholds(state.base_tf)
    sl_pct = clamp(max(risk_cfg.sl_min_pct, 1.7 * state.atr_pct), risk_cfg.sl_min_pct, risk_cfg.sl_max_pct)
    vol_desc = "cao" if state.vol_z >= 1.5 else "trung bình" if state.vol_z >= 0.5 else "thấp"
    risk_total = account * risk_cfg.risk_pct
    max_margin = account * risk_cfg.max_margin_pct
    t = state.tick
    ns = nearest_below(state.supports, state.price)
    nr = nearest_above(state.resistances, state.price)

    def cap_margin(s):
        if s["margin"] > max_margin:
            k = max_margin / s["margin"]; s = s.copy()
            s["margin"] *= k; s["notional"] *= k; s["risk_usdt"] *= k
        return s

    sr_info = ""
    if ns: sr_info += f"\nHỗ trợ gần: {fmt_price(ns.price,t)} (-{(state.price-ns.price)/state.price*100:.1f}%)"
    if nr: sr_info += f"\nKháng cự gần: {fmt_price(nr.price,t)} (+{(nr.price-state.price)/state.price*100:.1f}%)"
    btc_info = ""
    if state.symbol != "BTCUSDT":
        btc_info = f"\nBTC: {btc_data.get('trend')} (RSI {btc_data.get('rsi',50):.0f}, corr {'n/a' if corr!=corr else f'{corr:.2f}'})"

    rules = [
        "TP1 xong → dời SL về Entry (BE).",
        f"Ưu tiên nến xác nhận trên {state.base_tf} (rejection/break-structure).",
        f"RR tối thiểu tới TP1 = {risk_cfg.min_rr:.1f} (đã lọc tự động).",
        "Nếu volume spike bất thường: giảm size hoặc NO_TRADE.",
        f"⚠️ Nếu CẢ 3 lệnh cùng khớp, tổng risk ≈ {risk_cfg.risk_pct*100*1.35:.2f}% "
        f"(1.35x mức {risk_cfg.risk_pct*100:.2f}%).",
    ]
    if state.symbol != "BTCUSDT":
        rules.append(f"BTC FILTER: kiểm tra BTC ({btc_data.get('trend')}) trước khi trade.")

    def no_trade(reason_extra=""):
        judgement = (
            f"Regime {regime_txt}. Edge chưa đủ/không hợp lệ để vào lệnh. "
            f"RSI base/confirm {state.rsi_base:.1f}/{state.rsi_confirm:.1f}. "
            f"Volume {vol_desc}. Divergence: {state.divergence}. Gợi ý: {lean} (gap ~{gap})."
            f"{reason_extra}{btc_info}{sr_info}")
        return Setup(mode="NO_TRADE", confidence=conf, lean=lean, lean_score=gap,
                     judgement=judgement, score_short=short_rep, score_long=long_rep,
                     invalidation="NO TRADE: chờ cực trị + vùng cấu trúc + nến xác nhận.",
                     rules=rules, p_win=p_win, prob_source=prob_source, regime=regime_txt)

    if mode == "NO_TRADE":
        return no_trade()

    # ---- REGIME GATE [#5]: chặn fade ngược trend khi volatility bung ----
    counter = (mode == "LONG" and state.trend_regime == "TREND_DOWN") or \
              (mode == "SHORT" and state.trend_regime == "TREND_UP")
    if counter and state.vol_regime == "EXPANSION":
        return no_trade(" [REGIME GATE] Không fade ngược trend khi volatility đang bung.")

    risk1, risk2, risk3 = risk_total * 0.55, risk_total * 0.45, risk_total * 0.35

    if mode == "SHORT":
        zone1_mid = (min(state.price*0.999, nr.price*0.998) if nr
                     else min(state.price*0.999, state.swing_high*0.998))
        zone1 = (zone1_mid, max(state.price*1.001, state.swing_high))
        zone2 = (state.swing_high*1.0045*0.999, state.swing_high*1.0045*1.001)
        zone3 = (state.swing_high*1.0105*0.999, state.swing_high*1.0105*1.001)
        e1, e2, e3 = sum(zone1)/2, sum(zone2)/2, sum(zone3)/2
        sl1, sl2, sl3 = e1*(1+sl_pct), e2*(1+sl_pct), e3*(1+sl_pct*1.15)
        sup = sorted_by_distance([lv for lv in state.supports if lv.price < state.price], state.price)
        tp1 = min(state.ema20_base, sup[0].price) if sup else min(state.ema20_base, state.price*0.995)
        tp2 = min(state.ema50_base, sup[1].price) if len(sup) > 1 else min(state.ema50_base, state.price*0.990)
        tp3 = min(state.swing_low, sup[2].price) if len(sup) > 2 else min(state.swing_low, state.price*0.982)
        tp1, tp2, tp3 = sorted([tp1, tp2, tp3], reverse=True)
        rr = abs(tp1 - e1) / max(abs(e1 - sl1), 1e-9)
        invalid = (f"❌ Huỷ SHORT nếu {state.base_tf} đóng trên {fmt_price(zone3[1]*1.002,t)} volume tăng, "
                   f"hoặc RSI confirm giữ > {max(75, th['ob_conf']+5):.0f} lâu (bull squeeze).")
        jm = "Fade rally (SHORT pullback)"
    else:
        base_support = min(state.ema20_base, state.ema50_base)
        zone1_mid = min(base_support, ns.price) if ns else base_support
        zone1 = (zone1_mid*0.999, zone1_mid*1.001)
        zone2 = (min(state.swing_low*1.002, state.price*0.997)*0.999, min(state.swing_low*1.002, state.price*0.997)*1.001)
        zone3 = (state.swing_low*0.9925*0.999, state.swing_low*0.9925*1.001)
        e1, e2, e3 = sum(zone1)/2, sum(zone2)/2, sum(zone3)/2
        sl1, sl2, sl3 = e1*(1-sl_pct), e2*(1-sl_pct), e3*(1-sl_pct*1.15)
        res = sorted_by_distance([lv for lv in state.resistances if lv.price > state.price], state.price)
        tp1 = max(state.ema20_base, res[0].price) if res else max(state.ema20_base, state.price*1.005)
        tp2 = max(state.ema50_base, res[1].price) if len(res) > 1 else max(state.ema50_base, state.price*1.012)
        tp3 = max(state.swing_high*0.997, res[2].price) if len(res) > 2 else max(state.swing_high*0.997, state.price*1.020)
        tp1, tp2, tp3 = sorted([tp1, tp2, tp3])
        rr = abs(tp1 - e1) / max(abs(e1 - sl1), 1e-9)
        invalid = (f"❌ Huỷ LONG nếu {state.base_tf} đóng dưới {fmt_price(zone3[0]*0.998,t)} volume tăng, "
                   f"hoặc RSI confirm giữ < {min(35, th['os_conf']-5):.0f} lâu (bear continuation).")
        jm = "Buy the dip (LONG bắt hồi)"

    # ---- RR FILTER [#14] ----
    if rr < risk_cfg.min_rr:
        return no_trade(f" [RR FILTER] RR tới TP1 = {rr:.2f} < {risk_cfg.min_rr:.1f} → EV kỳ vọng kém.")

    # ---- EV (nếu có xác suất) + cổng EV tuỳ chọn [#1] ----
    ev_r = None
    if p_win is not None:
        ev_r = expected_value_r(p_win, rr)
        if risk_cfg.use_ev_gate and ev_r <= 0:
            return no_trade(f" [EV GATE] EV = {ev_r:+.2f}R ≤ 0 (p_win {p_win:.2f}, RR {rr:.2f}).")

    s1 = cap_margin(_apply_sizing(account, leverage, risk1, abs(e1-sl1)/e1, state, risk_cfg, p_win, rr))
    s2 = cap_margin(_apply_sizing(account, leverage, risk2, abs(e2-sl2)/e2, state, risk_cfg, p_win, rr))
    s3 = cap_margin(_apply_sizing(account, leverage, risk3, abs(e3-sl3)/e3, state, risk_cfg, p_win, rr))

    pw_txt = "—" if p_win is None else f"{p_win*100:.0f}% ({prob_source})"
    ev_txt = "—" if ev_r is None else f"{ev_r:+.2f}R"
    judgement = (f"{jm}. Regime {regime_txt}. RR(TP1) {rr:.2f} | p_win {pw_txt} | EV {ev_txt}. "
                 f"RSI {state.rsi_base:.1f}/{state.rsi_confirm:.1f}. Volume {vol_desc}. "
                 f"Divergence: {state.divergence}.{btc_info}{sr_info}")

    return Setup(mode=mode, confidence=conf, lean=lean, lean_score=gap, judgement=judgement,
                 score_short=short_rep, score_long=long_rep,
                 zone1=zone1, zone2=zone2, zone3=zone3,
                 entry_mid_1=e1, entry_mid_2=e2, entry_mid_3=e3,
                 sl1=sl1, sl2=sl2, sl3=sl3, tp1=tp1, tp2=tp2, tp3=tp3,
                 invalidation=invalid, rules=rules, sizing1=s1, sizing2=s2, sizing3=s3,
                 rr=rr, ev_r=ev_r, p_win=p_win, prob_source=prob_source, regime=regime_txt)


# ===========================================================================
# Multi-Coin Manager
# ===========================================================================
class MultiCoinTracker:
    def __init__(self):
        self.coins = OrderedDict()

    def add_coin(self, symbol, state, setup, outlook=None):
        self.coins[symbol] = (state, setup, outlook)

    def get_coins(self):
        return self.coins.items()

    def clear(self):
        self.coins.clear()


# ===========================================================================
# LONG-TERM OUTLOOK (giữ nguyên từ v5.1/5.2)
# ===========================================================================
OUTLOOK_TTL = 3600.0


def _resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    d = df.set_index("open_time")
    agg = {"open": "first", "high": "max", "low": "min", "close": "last",
           "volume": "sum", "quote_asset_volume": "sum"}
    try:
        out = d.resample(rule).agg(agg)
    except ValueError:
        out = d.resample(rule.replace("ME", "M")).agg(agg)
    return out.dropna().reset_index()


def _linreg_log(close: np.ndarray) -> Tuple[float, float]:
    y = np.log(np.asarray(close, dtype=float)); x = np.arange(len(y), dtype=float)
    slope_, intercept = np.polyfit(x, y, 1)
    yhat = slope_ * x + intercept
    ss_res = float(((y - yhat) ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    return float(slope_), max(0.0, 1.0 - ss_res / ss_tot)


def _macd_hist(close: pd.Series, fast=12, slow=26, signal=9) -> float:
    macd_line = ema(close, fast) - ema(close, slow)
    return float((macd_line - macd_line.ewm(span=signal, adjust=False).mean()).iloc[-1])


def analyze_horizon(df_h: pd.DataFrame, horizon: str) -> Dict:
    n = len(df_h)
    cfg = {"1W": {"ema_fast": 10, "ema_slow": 30, "lookback": 26, "min_bars": 20, "slope_norm": 0.010},
           "1M": {"ema_fast": 6, "ema_slow": 12, "lookback": 12, "min_bars": 8, "slope_norm": 0.030}}[horizon]
    if n < cfg["min_bars"]:
        return {"horizon": horizon, "label": "INSUFFICIENT_DATA", "score": 0,
                "confidence": 0, "bars": n, "error": f"chỉ có {n} nến {horizon}"}
    close = df_h["close"].astype(float); price = float(close.iloc[-1])
    ema_f = float(ema(close, cfg["ema_fast"]).iloc[-1]); ema_s = float(ema(close, cfg["ema_slow"]).iloc[-1])
    lb = min(cfg["lookback"], n); slope_pb, r2 = _linreg_log(close.tail(lb).values)
    rsi_p = min(14, max(5, n // 2)); rsi_h = float(rsi(close, rsi_p).iloc[-1])
    macd_h = _macd_hist(close); up_ratio = float((close.diff().tail(lb) > 0).mean())
    atr_h = float(atr(df_h, min(14, max(5, n // 2))).iloc[-1])
    score = 0.0
    if price > ema_f > ema_s: score += 30
    elif price < ema_f < ema_s: score -= 30
    elif price > ema_s: score += 10
    else: score -= 10
    strength = clamp(slope_pb / cfg["slope_norm"], -1.0, 1.0)
    score += 30 * strength * (0.4 + 0.6 * r2)
    score += 15 if macd_h > 0 else -15
    if rsi_h >= 60: score += 10
    elif rsi_h <= 40: score -= 10
    if rsi_h >= 80: score -= 5
    elif rsi_h <= 20: score += 5
    score += (up_ratio - 0.5) * 30
    score = clamp(score, -100, 100)
    label = ("STRONG_UP" if score >= 45 else "UP" if score >= 15 else
             "STRONG_DOWN" if score <= -45 else "DOWN" if score <= -15 else "SIDEWAYS")
    confidence = int(clamp(abs(score) * 0.6 + r2 * 100 * 0.4, 0, 100))
    if n < cfg["lookback"]:
        confidence = int(confidence * n / cfg["lookback"])
    proj_mid = price * math.exp(slope_pb)
    return {"horizon": horizon, "label": label, "score": int(round(score)),
            "confidence": confidence, "bars": n, "slope_pct_per_bar": slope_pb * 100, "r2": r2,
            "rsi": rsi_h, "macd_hist": macd_h, "up_ratio": up_ratio,
            "ema_fast": ema_f, "ema_slow": ema_s, "price": price,
            "proj_low": proj_mid - atr_h, "proj_mid": proj_mid, "proj_high": proj_mid + atr_h, "error": None}


def long_term_outlook(symbol: str, exchange: str = "binance") -> Dict:
    ex = normalize_exchange(exchange); sym = normalize_symbol(symbol)
    key = f"outlook:{ex}:{sym}"
    cached = _CACHE.get(key)
    if cached and (time.time() - cached[0]) < OUTLOOK_TTL:
        return cached[1]
    try:
        df_d = fetch_klines(sym, map_interval(ex, "1d"), limit=1000, exchange=ex)
        df_w = _resample_ohlc(df_d, "W"); df_m = _resample_ohlc(df_d, "ME")
        now = pd.Timestamp.now("UTC").tz_localize(None)
        if len(df_w) > 2 and (now - df_w["open_time"].iloc[-1]).days < 7: df_w = df_w.iloc[:-1]
        if len(df_m) > 2 and (now - df_m["open_time"].iloc[-1]).days < 28: df_m = df_m.iloc[:-1]
        out = {"weekly": analyze_horizon(df_w, "1W"), "monthly": analyze_horizon(df_m, "1M"),
               "daily_bars": len(df_d), "error": None}
    except Exception as e:
        out = {"weekly": None, "monthly": None, "daily_bars": 0, "error": str(e)[:100]}
    _CACHE[key] = (time.time(), out)
    return out


OUTLOOK_ARROW = {"STRONG_UP": "⇈", "UP": "↑", "SIDEWAYS": "→", "DOWN": "↓",
                 "STRONG_DOWN": "⇊", "INSUFFICIENT_DATA": "?"}
OUTLOOK_STYLE = {"STRONG_UP": "bold green", "UP": "green", "SIDEWAYS": "yellow",
                 "DOWN": "red", "STRONG_DOWN": "bold red", "INSUFFICIENT_DATA": "dim"}


def outlook_text(h: Optional[Dict], tick: float) -> str:
    if not h:
        return "N/A"
    if h.get("label") == "INSUFFICIENT_DATA":
        return f"{h['horizon']}: dữ liệu chưa đủ ({h['bars']} nến)"
    per = "tuần" if h["horizon"] == "1W" else "tháng"
    return (f"{h['horizon']}: {OUTLOOK_ARROW[h['label']]} {h['label']} "
            f"(score {h['score']:+d}, conf {h['confidence']}%) | "
            f"slope {h['slope_pct_per_bar']:+.2f}%/{per} (R²={h['r2']:.2f}) | RSI {h['rsi']:.0f} | "
            f"Vùng {per} tới: {fmt_price(h['proj_low'], tick)} – {fmt_price(h['proj_mid'], tick)} – {fmt_price(h['proj_high'], tick)}")


# ===========================================================================
# FACTOR BARS [#13] — thanh trực quan cho từng nhóm điểm
# ===========================================================================
FACTOR_CAP = {"Momentum": 20, "Location": 20, "TrendAlign": 22, "Confirmation": 14,
              "VolContext": 10, "BTC": 15, "LSTM": 12}
FACTOR_LABEL = {"Momentum": "Momentum", "Location": "Location", "TrendAlign": "Trend",
                "Confirmation": "Confirm", "VolContext": "Volume", "BTC": "BTC", "LSTM": "LSTM"}


def factor_bar(key: str, value: int, width: int = 8) -> str:
    cap = FACTOR_CAP.get(key, 20)
    filled = int(round(min(1.0, abs(value) / cap) * width))
    return f"{'■'*filled}{'□'*(width-filled)} {'+' if value >= 0 else '−'}{abs(int(value))}"


def render_factor_bars_text(rep: ScoreReport, symbol: str = "", width: int = 8) -> List[str]:
    lines = ["  FACTOR BARS (nhóm điểm — vì sao bot quyết định như vậy):"]
    for k in FACTOR_KEYS:
        if k == "BTC" and symbol == "BTCUSDT":
            continue
        if k == "LSTM" and rep.parts.get("LSTM", 0) == 0 and not USE_LSTM_LEAN:
            continue
        lines.append(f"    {FACTOR_LABEL.get(k, k):<9} {factor_bar(k, rep.parts.get(k, 0), width)}")
    return lines


# ===========================================================================
# MINI CHARTS + sparkline (giữ nguyên v5.2)
# ===========================================================================
try:
    import plotext as _plt
    PLOTEXT_OK = True
except Exception:
    PLOTEXT_OK = False

SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def sparkline(values, width: int = 40) -> str:
    vals = [float(v) for v in values if v == v]
    if len(vals) < 2:
        return "·" * width
    if len(vals) > width:
        idx = np.linspace(0, len(vals) - 1, width).round().astype(int)
        vals = [vals[i] for i in idx]
    lo, hi = min(vals), max(vals); rng = (hi - lo) or 1e-12
    return "".join(SPARK_BLOCKS[int((v - lo) / rng * (len(SPARK_BLOCKS) - 1))] for v in vals)


def _plotext_candles(df: pd.DataFrame, symbol: str, width: int = 76, height: int = 12) -> Optional[str]:
    try:
        d = df.tail(60)
        dates = [ts.strftime("%d/%m/%Y %H:%M:%S") for ts in d["open_time"]]
        data = {"Open": list(d["open"]), "High": list(d["high"]),
                "Low": list(d["low"]), "Close": list(d["close"])}
        _plt.clear_figure(); _plt.date_form("d/m/Y H:M:S"); _plt.plot_size(width, height)
        _plt.theme("clear"); _plt.candlestick(dates, data)
        _plt.title(f"{symbol} — 60 nến gần nhất (đã đóng)")
        return _plt.build()
    except Exception:
        return None


def mini_chart_lines(state: MarketState, width: int = 56) -> List[str]:
    df = state.df_base
    if df is None or len(df) < 10:
        return []
    if PLOTEXT_OK:
        chart = _plotext_candles(df, state.symbol)
        if chart:
            return chart.rstrip("\n").split("\n")
    close = df["close"].tail(60); rsi_s = rsi(df["close"], 14).tail(60)
    lo, hi = float(close.min()), float(close.max())
    chg = (float(close.iloc[-1]) / float(close.iloc[0]) - 1) * 100
    arrow = "▲" if chg >= 0 else "▼"
    return [f"Giá  {sparkline(close, width)} {arrow}{abs(chg):.1f}%",
            f"     high {fmt_price(hi, state.tick)} · low {fmt_price(lo, state.tick)} (60 nến {state.base_tf})",
            f"RSI  {sparkline(rsi_s, width)} {float(rsi_s.iloc[-1]):.0f}"]


def dashboard_spark(state: MarketState, width: int = 20) -> Tuple[str, bool]:
    df = state.df_base
    if df is None or len(df) < 5:
        return "·" * width, True
    close = df["close"].tail(40)
    return sparkline(close, width), bool(close.iloc[-1] >= close.iloc[0])


# ===========================================================================
# SIGNAL LOG — thêm cột rr, ev_r, p_win, regime (để backtest/calibrate) 
# ===========================================================================
SIGNAL_LOG_PATH = "signals_log.csv"


def log_signals(tracker: "MultiCoinTracker", path: str = SIGNAL_LOG_PATH) -> None:
    try:
        new_file = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as f:
            if new_file:
                f.write("timestamp,symbol,price,mode,confidence,prob_source,p_win,rr,ev_r,"
                        "trend_regime,vol_regime,rsi_base,rsi_confirm,atr_pct,vol_z,"
                        "adx,rvol,rs_btc,bbw_pctl,squeeze,liq_sweep,htf_trend,breakout,"
                        "Momentum,Location,TrendAlign,Confirmation,VolContext,BTC,LSTM,"
                        "outlook_1w,outlook_1m\n")
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            for symbol, (state, setup, outlook) in tracker.get_coins():
                ow = ((outlook or {}).get("weekly") or {}).get("label", "")
                om = ((outlook or {}).get("monthly") or {}).get("label", "")
                rep = setup.score_long if setup.mode == "LONG" else setup.score_short
                p = rep.parts if rep else {}
                pw = "" if setup.p_win is None else f"{setup.p_win:.4f}"
                ev = "" if setup.ev_r is None else f"{setup.ev_r:.4f}"
                rr = "" if setup.rr is None else f"{setup.rr:.4f}"
                psrc = "calibrated" if setup.prob_source.startswith("calibrated") else "heuristic"
                f.write(f"{ts},{symbol},{state.price:.8f},{setup.mode},{setup.confidence},"
                        f"{psrc},{pw},{rr},{ev},{state.trend_regime},{state.vol_regime},"
                        f"{state.rsi_base:.1f},{state.rsi_confirm:.1f},{state.atr_pct:.5f},{state.vol_z:.2f},"
                        f"{state.adx:.1f},{state.rvol:.2f},{state.rs_btc:.4f},{state.bbw_pctl:.3f},"
                        f"{int(state.squeeze)},{state.liq_sweep},{state.htf_trend},{state.breakout},"
                        f"{p.get('Momentum',0)},{p.get('Location',0)},{p.get('TrendAlign',0)},"
                        f"{p.get('Confirmation',0)},{p.get('VolContext',0)},{p.get('BTC',0)},{p.get('LSTM',0)},"
                        f"{ow},{om}\n")
    except Exception:
        pass


# ===========================================================================
# RENDER — text thuần (fallback)
# ===========================================================================
MODE_ICON = {"LONG": "🟢 LONG", "SHORT": "🔴 SHORT", "NO_TRADE": "⚪ NO TRADE", "ERROR": "❌ ERROR"}


def render_breakdown(title: str, rep: ScoreReport, symbol: str = "") -> str:
    lines = [f"  {title}: {rep.total}/100"]
    for k in FACTOR_KEYS:
        if k == "BTC" and symbol == "BTCUSDT":
            continue
        if k == "LSTM" and rep.parts.get("LSTM", 0) == 0 and not USE_LSTM_LEAN:
            continue
        lines.append(f"    - {k}: {rep.parts.get(k, 0):+d}  ({rep.notes.get(k, '')})")
    return "\n".join(lines)


def format_sr_levels_text(state: MarketState, levels: List[Level], prefix: str) -> str:
    if not levels:
        return f"{prefix}: Không tìm thấy mức rõ ràng"
    lines = []
    for i, lv in enumerate(sorted_by_distance(levels, state.price), 1):
        d = abs(lv.price - state.price) / state.price * 100
        arrow = "↑" if lv.price > state.price else "↓"
        extra = f" | {lv.desc}" if lv.desc else ""
        lines.append(f"  {i}. {fmt_price(lv.price, state.tick)} ({arrow}{d:.1f}%) "
                     f"- reaction {lv.score:.2f} [{lv.kind}]{extra}")
    return f"{prefix}:\n" + "\n".join(lines)


def key_level_warnings(state: MarketState) -> List[str]:
    warnings = []
    nr = nearest_above(state.resistances, state.price)
    ns = nearest_below(state.supports, state.price)
    if nr:
        d = (nr.price - state.price) / state.price
        if 0 < d < 0.02:
            warnings.append(f"⚠️ Giá gần RESISTANCE {fmt_price(nr.price, state.tick)} ({d*100:.1f}%)")
    if ns:
        d = (state.price - ns.price) / state.price
        if 0 < d < 0.02:
            warnings.append(f"⚠️ Giá gần SUPPORT {fmt_price(ns.price, state.tick)} ({d*100:.1f}%)")
    return warnings


def render_single_coin_text(state, setup, account, leverage, risk_cfg, btc_data, outlook=None) -> str:
    t = state.tick
    risk_usdt = account * risk_cfg.risk_pct; max_margin = account * risk_cfg.max_margin_pct
    btc_display = (f"BTC Trend: {btc_data['trend']} | RSI: {btc_data['rsi']:.1f} | corr "
                   f"{'n/a' if state.btc_corr != state.btc_corr else f'{state.btc_corr:.2f}'}"
                   if state.symbol != "BTCUSDT" else "Self Analysis (BTC không áp dụng correlation)")
    ol = outlook or {}
    ow_txt = outlook_text(ol.get("weekly"), t); om_txt = outlook_text(ol.get("monthly"), t)
    chart = mini_chart_lines(state)
    chart_block = ("\n".join("  " + ln for ln in chart) + "\n") if chart else ""
    pw = "—" if setup.p_win is None else f"{setup.p_win*100:.0f}% ({setup.prob_source})"
    rr = "—" if setup.rr is None else f"{setup.rr:.2f}"
    ev = "—" if setup.ev_r is None else f"{setup.ev_r:+.2f}R"
    head = f"""\
{MODE_ICON.get(setup.mode, setup.mode)}  {state.symbol} @ {fmt_price(state.price, t)}   Confidence {setup.confidence}/100   ({setup.lean}, gap ~{setup.lean_score})
  REGIME: {setup.regime or (state.trend_regime + ' / vol ' + state.vol_regime)}   |   RR(TP1) {rr}  |  p_win {pw}  |  EV {ev}

{chart_block}[1] INPUT
  Account {account:.2f} USDT | Lev x{leverage:g} | TF base={state.base_tf} confirm={state.confirm_tf}
  {btc_display}

[2] KEY LEVELS (100 nến đã đóng, gồm cả Volume Profile)
{format_sr_levels_text(state, state.resistances, "  RESISTANCE ↑")}
{format_sr_levels_text(state, state.supports, "  SUPPORT ↓")}
  Recent High/Low: {fmt_price(state.recent_high, t)} / {fmt_price(state.recent_low, t)} | POC {fmt_price(state.vp_poc, t)}

[2b] LONG-TERM OUTLOOK (resample từ nến ngày đã đóng)
  {ow_txt}
  {om_txt}

[3] INDICATORS
  RSI base/confirm: {state.rsi_base:.2f} / {state.rsi_confirm:.2f}
  EMA20/50 (base): {fmt_price(state.ema20_base, t)} / {fmt_price(state.ema50_base, t)} | EMA200 (confirm): {fmt_price(state.ema200_confirm, t)}
  ATR14: {fmt_price(state.atr_base, t)} (~{pct(state.atr_pct)}, pctl {state.atr_pctl:.2f}) | Vol z: {state.vol_z:.2f} | Slope: {state.trend_slope_confirm:.4f}
  ADX {state.adx:.0f} (+DI {state.plus_di:.0f}/-DI {state.minus_di:.0f}) | RVOL {state.rvol:.2f} | BBW pctl {state.bbw_pctl:.2f}{' [SQUEEZE]' if state.squeeze else ''} | RS vs BTC {state.rs_btc*100:+.1f}% | HTF {state.htf_trend or '-'} | Sweep {state.liq_sweep} | Breakout {state.breakout}
  Swing H/L: {fmt_price(state.swing_high, t)} / {fmt_price(state.swing_low, t)} | Divergence: {state.divergence}

[4] JUDGEMENT
  {setup.judgement}

[5] SCORE BREAKDOWN (mỗi nhóm chặn trần, không đếm trùng)
{render_breakdown("SHORT (Fade the Rally)", setup.score_short, state.symbol)}
{render_breakdown("LONG (Buy the Dip)", setup.score_long, state.symbol)}
{chr(10).join(render_factor_bars_text(setup.score_long if setup.score_long.total >= setup.score_short.total else setup.score_short, state.symbol))}
"""
    warnings = key_level_warnings(state)
    if warnings:
        head += "\n[!] KEY LEVEL WARNINGS\n" + "\n".join("  " + w for w in warnings) + "\n"
    rules = "\n".join([f"  - {r}" for r in (setup.rules or [])])
    if setup.mode == "NO_TRADE":
        return head + f"\n[6] NO TRADE RULES\n{rules}\n"

    def zone_str(z): return f"{fmt_price(z[0], t)} → {fmt_price(z[1], t)}"

    def order_block(idx, entry, sl, tp1, tp2, tp3, sizing):
        side = "SELL" if setup.mode == "SHORT" else "BUY"
        tp_line = f"{fmt_price(tp1, t)} / {fmt_price(tp2, t)}" + (f" / {fmt_price(tp3, t)}" if tp3 is not None else "")
        label = "MARKET/Trigger" if idx == 1 else "LIMIT"
        return (f"  {idx}) {side} {label}: Entry {fmt_price(entry, t)} | SL {fmt_price(sl, t)} | TP {tp_line}\n"
                f"     Notional ~{sizing['notional']:.2f} | Margin ~{sizing['margin']:.2f} | Risk ~{sizing['risk_usdt']:.2f} USDT")
    body = f"""
[6] ENTRY ZONES
  Zone 1: {zone_str(setup.zone1)} | Zone 2: {zone_str(setup.zone2)} | Zone 3: {zone_str(setup.zone3)}

[7] ORDERS  (risk mục tiêu {risk_usdt:.2f} USDT | margin cap {max_margin:.2f} USDT)
{order_block(1, setup.entry_mid_1, setup.sl1, setup.tp1, setup.tp2, setup.tp3, setup.sizing1)}
{order_block(2, setup.entry_mid_2, setup.sl2, setup.tp1, setup.tp2, setup.tp3, setup.sizing2)}
{order_block(3, setup.entry_mid_3, setup.sl3, setup.tp1, setup.tp2, None, setup.sizing3)}

[8] INVALIDATION
  {setup.invalidation}

[9] MANAGEMENT RULES
{rules}
"""
    return head + body


def render_multi_coins_text(tracker, account, leverage, risk_cfg, btc_data) -> str:
    out = [f"{'='*78}\nMULTI-COIN TRACKER v7.0 | {len(tracker.coins)} coin | {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'='*78}"]
    for i, (symbol, (state, setup, outlook)) in enumerate(tracker.get_coins(), 1):
        out.append(f"\n{'-'*78}\nCOIN {i}/{len(tracker.coins)}: {symbol}\n{'-'*78}")
        out.append(render_single_coin_text(state, setup, account, leverage, risk_cfg, btc_data, outlook))
    return "\n".join(out)


# ===========================================================================
# RENDER — rich UI
# ===========================================================================
MODE_STYLE = {"LONG": "bold green", "SHORT": "bold red", "NO_TRADE": "dim", "ERROR": "bold yellow"}


def _spark_cell(state: MarketState) -> "Text":
    sp, up = dashboard_spark(state, 18)
    return Text(sp, style="green" if up else "red")


def _outlook_cell(outlook: Optional[Dict], key: str) -> "Text":
    h = (outlook or {}).get(key)
    if not h or h.get("label") == "INSUFFICIENT_DATA":
        return Text("?", style="dim")
    return Text(f"{OUTLOOK_ARROW[h['label']]} {h['confidence']}%", style=OUTLOOK_STYLE[h['label']])


def rich_dashboard(tracker, btc_data, dom) -> "Table":
    tb = Table(title=f"📊 DASHBOARD v7 | {time.strftime('%Y-%m-%d %H:%M:%S')} | "
                     f"BTC: {btc_data['trend']} (RSI {btc_data['rsi']:.0f}) | {dom.get('state','?')}",
               box=box.SIMPLE_HEAVY, header_style="bold cyan", expand=True)
    for col in ("Coin", "Giá", "Mode", "Conf", "Regime", "RR", "p_win", "RSI b/c", "ATR%", "S↓", "R↑", "1W", "1M", "40 nến"):
        tb.add_column(col, justify="right" if col != "Coin" else "left")
    for symbol, (state, setup, outlook) in tracker.get_coins():
        ns = nearest_below(state.supports, state.price); nr = nearest_above(state.resistances, state.price)
        style = MODE_STYLE.get(setup.mode, "")
        conf_style = "green" if setup.confidence >= 70 else "yellow" if setup.confidence >= 55 else "dim"
        rr = "—" if setup.rr is None else f"{setup.rr:.1f}"
        pw = "—" if setup.p_win is None else f"{setup.p_win*100:.0f}%"
        reg = f"{'U' if state.trend_regime=='TREND_UP' else 'D' if state.trend_regime=='TREND_DOWN' else 'R'}/" \
              f"{state.vol_regime[0]}"
        tb.add_row(f"[bold]{symbol}[/bold]", fmt_price(state.price, state.tick),
                   Text(setup.mode, style=style), Text(f"{setup.confidence}", style=conf_style),
                   reg, rr, pw, f"{state.rsi_base:.0f}/{state.rsi_confirm:.0f}", pct(state.atr_pct),
                   fmt_price(ns.price, state.tick) if ns else "—",
                   fmt_price(nr.price, state.tick) if nr else "—",
                   _outlook_cell(outlook, "weekly"), _outlook_cell(outlook, "monthly"), _spark_cell(state))
    return tb


def rich_coin_panel(state, setup, account, leverage, risk_cfg, btc_data, outlook=None) -> "Panel":
    t = state.tick; style = MODE_STYLE.get(setup.mode, "")
    parts = []
    chart = mini_chart_lines(state)
    if chart:
        joined = "\n".join(chart)
        parts.append(Text.from_ansi(joined) if PLOTEXT_OK else Text(joined, style="cyan"))

    kl = Table(box=box.SIMPLE, show_header=True, header_style="bold", padding=(0, 1))
    kl.add_column("Loại"); kl.add_column("Giá", justify="right")
    kl.add_column("Cách giá", justify="right"); kl.add_column("Reaction", justify="right"); kl.add_column("Ghi chú")
    for lv in sorted_by_distance(state.resistances, state.price):
        d = (lv.price - state.price) / state.price * 100
        kl.add_row("[red]R ↑[/red]", fmt_price(lv.price, t), f"+{d:.1f}%", f"{lv.score:.2f}", f"[{lv.kind}] {lv.desc}")
    for lv in sorted_by_distance(state.supports, state.price):
        d = (state.price - lv.price) / state.price * 100
        kl.add_row("[green]S ↓[/green]", fmt_price(lv.price, t), f"-{d:.1f}%", f"{lv.score:.2f}", f"[{lv.kind}] {lv.desc}")
    parts.append(kl)

    parts.append(Text.from_markup(
        f"RSI [bold]{state.rsi_base:.1f}[/bold]/{state.rsi_confirm:.1f}  "
        f"EMA20/50 {fmt_price(state.ema20_base,t)}/{fmt_price(state.ema50_base,t)}  "
        f"ATR {pct(state.atr_pct)}(pctl {state.atr_pctl:.2f})  Vol z {state.vol_z:.2f}  "
        f"Slope {state.trend_slope_confirm:.4f}  {state.divergence}"))
    parts.append(Text.from_markup(
        f"ADX [bold]{state.adx:.0f}[/bold] (+DI {state.plus_di:.0f}/-DI {state.minus_di:.0f})  "
        f"RVOL {state.rvol:.2f}  BBW pctl {state.bbw_pctl:.2f}{' [bold yellow]SQUEEZE[/]' if state.squeeze else ''}  "
        f"RS {state.rs_btc*100:+.1f}%  HTF {state.htf_trend or '-'}  Sweep {state.liq_sweep}  BO {state.breakout}"))
    parts.append(Text.from_markup(
        f"[bold]REGIME[/bold] {setup.regime or (state.trend_regime + ' / ' + state.vol_regime)}"))

    for w in key_level_warnings(state):
        parts.append(Text(w, style="bold yellow"))

    if outlook and not outlook.get("error"):
        for key in ("weekly", "monthly"):
            h = outlook.get(key)
            if h:
                parts.append(Text.from_markup(
                    f"[{OUTLOOK_STYLE.get(h.get('label','INSUFFICIENT_DATA'),'dim')}]🗓 {outlook_text(h, t)}[/]"))
    elif outlook and outlook.get("error"):
        parts.append(Text(f"🗓 Long-term outlook lỗi: {outlook['error']}", style="dim"))

    parts.append(Text(setup.judgement.strip(), style="italic"))

    rr = "—" if setup.rr is None else f"{setup.rr:.2f}"
    pw = "—" if setup.p_win is None else f"{setup.p_win*100:.0f}% ({setup.prob_source})"
    ev = "—" if setup.ev_r is None else f"{setup.ev_r:+.2f}R"
    parts.append(Text.from_markup(
        f"SHORT [red]{setup.score_short.total}[/red]/100   LONG [green]{setup.score_long.total}[/green]/100   "
        f"RR {rr} | p_win {pw} | EV {ev}"))
    lead_rep = setup.score_long if setup.score_long.total >= setup.score_short.total else setup.score_short
    parts.append(Text("\n".join(render_factor_bars_text(lead_rep, state.symbol)), style="cyan"))

    if setup.mode in ("LONG", "SHORT"):
        ot = Table(box=box.SIMPLE, header_style="bold", padding=(0, 1))
        for col in ("#", "Lệnh", "Entry", "SL", "TP1/TP2/TP3", "Notional", "Margin", "Risk"):
            ot.add_column(col, justify="right")
        side = "SELL" if setup.mode == "SHORT" else "BUY"
        for idx, (e, sl, sz, tp3) in enumerate(
                [(setup.entry_mid_1, setup.sl1, setup.sizing1, setup.tp3),
                 (setup.entry_mid_2, setup.sl2, setup.sizing2, setup.tp3),
                 (setup.entry_mid_3, setup.sl3, setup.sizing3, None)], 1):
            tp_line = f"{fmt_price(setup.tp1,t)}/{fmt_price(setup.tp2,t)}" + (f"/{fmt_price(tp3,t)}" if tp3 else "")
            ot.add_row(str(idx), f"{side} {'MKT' if idx==1 else 'LIMIT'}", fmt_price(e, t), fmt_price(sl, t),
                       tp_line, f"{sz['notional']:.1f}", f"{sz['margin']:.1f}", f"{sz['risk_usdt']:.2f}")
        parts.append(ot)
        parts.append(Text(setup.invalidation or "", style="red"))
    parts.append(Text("\n".join(f"• {r}" for r in (setup.rules or [])), style="dim"))

    title = f"{state.symbol} @ {fmt_price(state.price, t)}  —  {setup.mode}  {setup.confidence}/100  ({setup.lean})"
    return Panel(Group(*parts), title=Text(title, style=style), border_style=style or "white", expand=True)


def render_rich(tracker, account, leverage, risk_cfg, btc_data, dom, refresh_sec):
    console.clear()
    console.print(rich_dashboard(tracker, btc_data, dom))
    for symbol, (state, setup, outlook) in tracker.get_coins():
        console.print(rich_coin_panel(state, setup, account, leverage, risk_cfg, btc_data, outlook))
    console.print(f"[dim]Refresh sau {refresh_sec}s — Ctrl+C để dừng. "
                  f"Indicator trên nến ĐÃ ĐÓNG (không repaint). "
                  f"{'Model xác suất: ĐÃ nạp' if _EDGE_MODEL else 'Xác suất: heuristic (chưa hiệu chỉnh — chạy backtest để calibrate)'}[/dim]")


# ===========================================================================
# Auto-refresh loop
# ===========================================================================
def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def execution_main():
    print("=== 2-WAY PLANNER v7.0 (Quantified TA Engine) ===")
    print("✅ Pipeline score→p_win→EV→trade (p_win LUÔN hiện; ghi rõ khi 'chưa hiệu chỉnh')")
    print("✅ ADX + Bollinger Band Width/squeeze | S/R có touch/age | Liquidity sweep | break+retest")
    print("✅ RVOL + effort/result | Relative strength vs BTC | MTF bias khung cao hơn")
    print("✅ Confluence override (không bỏ lỡ setup tốt gap nhỏ) | FACTOR BARS trực quan")
    print(f"✅ Xác suất: {'MODEL ĐÃ NẠP (' + EDGE_MODEL_PATH + ')' if _EDGE_MODEL else 'heuristic — dùng factor_report()/backtest để calibrate'}")
    print(f"✅ Ghi tín hiệu (nhóm điểm + ADX/RVOL/RS/sweep + RR/EV) vào {SIGNAL_LOG_PATH}")
    if not PLOTEXT_OK:
        print("ℹ️  Cài 'plotext' để có chart nến trong terminal: pip install plotext")
    if not RICH_OK:
        print("ℹ️  Chưa cài 'rich' → dùng giao diện text. Cài: pip install rich")

    print("\nSelect Exchange:  1) Binance   2) MEXC   3) Bybit")
    ex_raw = input("Your choice [default 1]: ").strip() or "1"
    exchange = EXCHANGE_MENU.get(ex_raw, normalize_exchange(ex_raw))
    if exchange not in EXCHANGES:
        raise ValueError(f"Exchange invalid. Choose: {', '.join(EXCHANGES)}")

    print("\nSelect Symbols (max 3):")
    print("Menu: 1) BTCUSDT 2) ETHUSDT 3) BNBUSDT 4) SOLUSDT 5) XRPUSDT")
    print("      6) ADAUSDT 7) AVAXUSDT 8) DOTUSDT 9) DOGEUSDT")
    sym_raw = input("Enter choice(s) e.g. '1,2,3' or custom symbols: ").strip()
    symbols = []
    for choice in [c.strip() for c in sym_raw.split(",")][:3]:
        if choice:
            symbols.append(SYMBOL_MENU.get(choice, normalize_symbol(choice)))
    if not symbols:
        symbols = ["BTCUSDT"]
    while len(symbols) < 3:
        if input(f"Add more coin? ({len(symbols)}/3) [y/N]: ").strip().lower() != "y":
            break
        more = input(f"Enter symbol {len(symbols)+1}: ").strip()
        symbols.append(SYMBOL_MENU.get(more, normalize_symbol(more)))
    print(f"\nTracking {len(symbols)} coin(s): {', '.join(symbols)}")

    print("\nSelect TF preset:  1) 15m/1h   2) 1h/4h   3) 4h/1d   (Enter = manual)")
    tf_choice = input("Your choice: ").strip()
    if tf_choice in TF_PRESETS:
        base_tf, confirm_tf = TF_PRESETS[tf_choice]
    else:
        base_tf = input("Base TF (1m/5m/15m/1h/4h/1d) [default 5m]: ").strip() or "5m"
        confirm_tf = input("Confirm TF (15m/1h/4h/1d) [default 15m]: ").strip() or "15m"
    map_interval(exchange, base_tf); map_interval(exchange, confirm_tf)

    account = float(input("Account size (USDT): ").strip())
    lev = float(input("Leverage (e.g., 5): ").strip())
    refresh_in = input("Refresh every N seconds [default 60]: ").strip()
    refresh_sec = max(15, int(refresh_in)) if refresh_in else 60

    risk_cfg = RiskConfig(risk_pct=0.01, max_margin_pct=0.40, sl_min_pct=0.006, sl_max_pct=0.020,
                          min_rr=MIN_RR, use_ev_gate=USE_EV_GATE,
                          vol_target_pct=VOL_TARGET_PCT, kelly_fraction=KELLY_FRACTION)

    print(f"\nStarting tracker... (Ctrl+C to stop)\n")
    tracker = MultiCoinTracker()
    try:
        while True:
            tracker.clear()
            btc_data = get_btc_trend(exchange)
            dom = btc_dominance_proxy(exchange)
            btc_closes = btc_data.get("closes")
            for symbol in symbols:
                try:
                    state = build_market_state(symbol, base_tf, confirm_tf, exchange=exchange, btc_closes=btc_closes)
                    setup = build_setup(state, account, lev, risk_cfg, btc_data, dom)
                    outlook = long_term_outlook(symbol, exchange)
                    tracker.add_coin(symbol, state, setup, outlook)
                except Exception as e:
                    err = f"{type(e).__name__}: {str(e)[:120]}"
                    error_state = MarketState(
                        exchange=exchange, symbol=symbol, price=0.0, tick=0.001,
                        base_tf=base_tf, confirm_tf=confirm_tf, rsi_base=0.0, rsi_confirm=0.0,
                        ema20_base=0.0, ema50_base=0.0, ema200_confirm=0.0, atr_base=0.0, atr_pct=0.0,
                        swing_high=0.0, swing_low=0.0, vol_z=0.0, trend_slope_confirm=0.0,
                        divergence="N/A", supports=[], resistances=[], recent_high=0.0, recent_low=0.0)
                    error_setup = Setup(mode="ERROR", confidence=0, lean="ERROR", lean_score=0,
                        judgement=f"❌ Không lấy được dữ liệu cho {symbol}: {err}",
                        score_short=ScoreReport(0, {}, {"Error": err}),
                        score_long=ScoreReport(0, {}, {"Error": err}),
                        invalidation="ERROR: cannot fetch data", rules=[], error=err)
                    tracker.add_coin(symbol, error_state, error_setup, None)

            if RICH_OK:
                render_rich(tracker, account, lev, risk_cfg, btc_data, dom, refresh_sec)
            else:
                clear_screen()
                print(render_multi_coins_text(tracker, account, lev, risk_cfg, btc_data))
                print(f"\nNext update in {refresh_sec} seconds... (Ctrl+C to stop)")

            log_signals(tracker)
            time.sleep(refresh_sec)
    except KeyboardInterrupt:
        print("\n\nMulti-coin tracker stopped by user. Bye!\n")



# ###########################################################################
# ###############  INVESTMENT ENGINE (đã gộp — nâng cấp v2)  #################
# ###########################################################################
USE_FEAR_GREED = False          # nếu True sẽ thử gọi alternative.me (cần mạng); mặc định TẮT
GRADES = ["D", "C", "B", "B+", "A"]   # thứ tự tăng dần


def _downgrade(g: str, steps: int = 1) -> str:
    i = max(0, GRADES.index(g) - steps)
    return GRADES[i]


# ===========================================================================
# Helper toán học (độc lập để test offline)
# ===========================================================================
def _loglin(y: np.ndarray) -> Optional[Dict]:
    """Hồi quy tuyến tính trên log-giá. Trả slope/bar, r2, sigma (std log-return)."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y) & (y > 0)]
    n = len(y)
    if n < 8:
        return None
    x = np.arange(n); ly = np.log(y)
    b1, b0 = np.polyfit(x, ly, 1)
    fit = b0 + b1 * x
    ss_res = float(np.sum((ly - fit) ** 2)); ss_tot = float(np.sum((ly - ly.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    sigma = float(np.std(np.diff(ly))) if n > 2 else 0.0
    return {"slope": float(b1), "intercept": float(b0), "r2": float(r2), "sigma": sigma, "n": n}


def _ret_over(closes: np.ndarray, bars: int) -> Optional[float]:
    if len(closes) > bars > 0:
        base = closes[-1 - bars]
        if base > 0:
            return float(closes[-1] / base - 1.0)
    return None


def _pctl(series: pd.Series, value: float, lookback: int) -> float:
    return percentile_rank(series, value, lookback=lookback)


# ===========================================================================
# LAYER 2 — LONG-TERM (Year / Quarter / Month)
# ===========================================================================
def long_term_trend(dfW: pd.DataFrame, dfM: pd.DataFrame) -> Dict:
    """[YEAR-A] Trend dài hạn: weekly EMA stack (thay cho monthly EMA200 bất khả thi)
    + độ dốc monthly. score>0 bullish, <0 bearish."""
    price = float(dfW["close"].iloc[-1]); score = 0; parts = []
    for span, pts in [(20, 3), (50, 4), (100, 5)]:
        if len(dfW) >= span:
            e = float(ema(dfW["close"], span).iloc[-1])
            if price > e:
                score += pts; parts.append(f"W>EMA{span}W")
            else:
                score -= pts; parts.append(f"W<EMA{span}W")
    mproj = _loglin(dfM["close"].tail(36).values) if len(dfM) >= 8 else None
    if mproj:
        score += 4 if mproj["slope"] > 0 else -4
    label = "Bullish dài hạn" if score >= 6 else "Bearish dài hạn" if score <= -6 else "Trung tính / tích luỹ"
    return {"score": score, "label": label, "notes": ", ".join(parts) or "thiếu dữ liệu weekly",
            "monthly_slope": (mproj["slope"] if mproj else 0.0),
            "monthly_r2": (mproj["r2"] if mproj else 0.0)}


def cagr_and_returns(daily: pd.DataFrame) -> Dict:
    """[YEAR-B] Lợi nhuận 1y/2y + CAGR annualize theo lịch sử có sẵn."""
    c = daily["close"].values.astype(float); n = len(c)
    cagr = ((c[-1] / c[0]) ** (365.0 / n) - 1.0) if (n > 200 and c[0] > 0) else None
    return {"r_1y": _ret_over(c, 365), "r_2y": _ret_over(c, 730), "cagr": cagr, "days": n}


def relative_strength(daily: pd.DataFrame, btc: Optional[pd.DataFrame],
                      eth: Optional[pd.DataFrame], days: int = 90) -> Dict:
    """[YEAR-B/WEEK-B] Sức mạnh tương đối vs BTC & ETH."""
    def r(d): return _ret_over(d["close"].values.astype(float), days) if d is not None else None
    rc, rb, re = r(daily), r(btc), r(eth)
    return {"coin": rc, "days": days,
            "vs_btc": (rc - rb) if (rc is not None and rb is not None) else None,
            "vs_eth": (rc - re) if (rc is not None and re is not None) else None}


def drawdown_from_ath(daily: pd.DataFrame) -> Dict:
    """[YEAR-C] Sụt giảm từ đỉnh (trong lịch sử có sẵn)."""
    close = daily["close"]
    ath = float(close.cummax().iloc[-1]); price = float(close.iloc[-1])
    return {"ath": ath, "price": price, "drawdown": (price / ath - 1.0) if ath > 0 else 0.0}


def volatility_stability(dfW: pd.DataFrame) -> Dict:
    """[YEAR-D] Ổn định vs siêu đầu cơ: ATR% tuần + percentile 52 tuần."""
    if len(dfW) < 20:
        return {"atr_pct": 0.0, "atr_pctl": 0.5, "stdev_52w": 0.0, "label": "thiếu dữ liệu"}
    atr_w = atr(dfW, 14); atrp = (atr_w / dfW["close"]).replace([np.inf, -np.inf], np.nan).dropna()
    cur = float(atrp.iloc[-1]) if len(atrp) else 0.0
    pctl = _pctl(atrp, cur, lookback=min(104, len(atrp)))
    wret = np.log(dfW["close"]).diff().dropna()
    stdev = float(wret.tail(52).std()) if len(wret) else 0.0
    label = "ổn định" if pctl < 0.40 else "đầu cơ cao" if pctl > 0.75 else "trung bình"
    return {"atr_pct": cur, "atr_pctl": pctl, "stdev_52w": stdev, "label": label}


def cycle_phase(daily: pd.DataFrame) -> Dict:
    """[YEAR-E] Pha chu kỳ (heuristic từ price/volume/range — KHÔNG phải Wyckoff đầy đủ)."""
    close = daily["close"]; n = len(close)
    if n < 210:
        return {"phase": "Chưa đủ dữ liệu", "note": f"cần ~210 nến ngày, có {n}"}
    ma = close.rolling(200).mean()
    price = float(close.iloc[-1]); ma_last = float(ma.iloc[-1])
    yr = daily.tail(365); hi = float(yr["high"].max()); lo = float(yr["low"].min())
    pos = (price - lo) / ((hi - lo) + 1e-9)          # vị trí trong range 1 năm (0..1)
    v_now = float(daily["quote_asset_volume"].tail(30).mean())
    v_prev = float(daily["quote_asset_volume"].tail(120).head(90).mean()) or 1e-9
    v_rising = v_now > v_prev * 1.15
    above = price >= ma_last
    trend_recent = float(close.iloc[-1] / close.iloc[-30] - 1.0) if n > 30 else 0.0
    if not above and pos < 0.40 and not v_rising:
        phase = "Accumulation (tích luỹ)"
    elif above and v_rising and pos < 0.85:
        phase = "Expansion / Markup (tăng giá)"
    elif above and pos >= 0.80 and not v_rising:
        phase = "Distribution (phân phối)"
    elif not above and trend_recent < -0.05:
        phase = "Markdown (giảm giá)"
    else:
        phase = "Transition (chuyển tiếp)"
    return {"phase": phase, "pos_in_year": pos, "above_ma200d": above, "vol_rising": v_rising}


# ---- MONTH ----
def market_structure(df: pd.DataFrame, left: int = 3, right: int = 3) -> Dict:
    """HH/HL vs LH/LL + BOS + CHOCH từ pivot. Dùng cho monthly/weekly structure."""
    highs = df["high"].values.astype(float); lows = df["low"].values.astype(float)
    piv = find_pivots(highs, left, right)
    ph = [(i, v) for (i, v, k) in piv if k == "H"]
    piv2 = find_pivots(lows, left, right)
    pl = [(i, v) for (i, v, k) in piv2 if k == "L"]
    last_close = float(df["close"].iloc[-1])
    hh = ph[-1][1] > ph[-2][1] if len(ph) >= 2 else None
    hl = pl[-1][1] > pl[-2][1] if len(pl) >= 2 else None
    last_ph = ph[-1][1] if ph else None
    last_pl = pl[-1][1] if pl else None
    if hh and hl:
        structure = "HH-HL (uptrend)"
    elif hh is False and hl is False:
        structure = "LH-LL (downtrend)"
    else:
        structure = "Mixed / transition"
    bos = "none"
    if last_ph is not None and last_close > last_ph:
        bos = "BOS up (phá đỉnh gần nhất)"
    elif last_pl is not None and last_close < last_pl:
        bos = "BOS down (thủng đáy gần nhất)"
    choch = "none"
    if hh is False and hl is False and last_ph is not None and last_close > last_ph:
        choch = "CHOCH up (đảo hướng lên)"
    elif hh and hl and last_pl is not None and last_close < last_pl:
        choch = "CHOCH down (đảo hướng xuống)"
    return {"structure": structure, "bos": bos, "choch": choch, "hh": hh, "hl": hl}


def rsi_regime(closes: np.ndarray, period: int = 14) -> Dict:
    """[MONTH] RSI theo REGIME (không phải 70=bán). Bull dao động cao, bear dao động thấp."""
    s = pd.Series(closes, dtype=float)
    if len(s) < period + 2:
        return {"rsi": float("nan"), "regime": "thiếu dữ liệu"}
    r = float(rsi(s, period).iloc[-1])
    regime = "Bull (mạnh)" if r >= 60 else "Bull/Neutral" if r >= 45 else "Bear/Neutral" if r >= 30 else "Bear (yếu)"
    return {"rsi": r, "regime": regime}


def monthly_volume_expansion(dfM: pd.DataFrame) -> Dict:
    """[MONTH] 3 tháng volume↑ & giá↑ → có thể là dòng tiền lớn."""
    q = dfM["quote_asset_volume"].values.astype(float); c = dfM["close"].values.astype(float)
    if len(c) < 4:
        return {"expanding": False, "note": "thiếu dữ liệu tháng"}
    expanding = bool(q[-1] > q[-2] > q[-3] and c[-1] > c[-3])
    return {"expanding": expanding,
            "note": "volume 3 tháng tăng dần cùng giá" if expanding else "chưa thấy mở rộng volume rõ"}


# ===========================================================================
# LAYER 3 — SWING (Week / Day)
# ===========================================================================
def weekly_trend_health(dfW: pd.DataFrame) -> Dict:
    """[WEEK-A] Sức khoẻ xu hướng: slope, R², ADX + EMA alignment."""
    proj = _loglin(dfW["close"].tail(104).values) if len(dfW) >= 8 else None
    adx_w, pdi, mdi = adx(dfW, 14) if len(dfW) >= 20 else (0.0, 0.0, 0.0)
    price = float(dfW["close"].iloc[-1])
    e20 = float(ema(dfW["close"], 20).iloc[-1]) if len(dfW) >= 20 else price
    e50 = float(ema(dfW["close"], 50).iloc[-1]) if len(dfW) >= 50 else e20
    return {"slope": (proj["slope"] if proj else 0.0), "r2": (proj["r2"] if proj else 0.0),
            "adx": adx_w, "aligned": price > e20 > e50, "e20": e20, "e50": e50}


def weekly_compression(dfW: pd.DataFrame) -> Dict:
    """[WEEK-C] Nén: ATR percentile + BBW percentile. Thấp nhất nhiều năm → sắp breakout."""
    if len(dfW) < 25:
        return {"atr_pctl": 0.5, "bbw_pctl": 0.5, "compressed": False}
    atr_w = atr(dfW, 14); atrp = (atr_w / dfW["close"]).replace([np.inf, -np.inf], np.nan).dropna()
    a_pctl = _pctl(atrp, float(atrp.iloc[-1]), lookback=min(104, len(atrp)))
    bbw = bb_width_series(dfW["close"], 20, 2.0).dropna()
    b_pctl = _pctl(bbw, float(bbw.iloc[-1]), lookback=min(104, len(bbw))) if len(bbw) else 0.5
    return {"atr_pctl": a_pctl, "bbw_pctl": b_pctl, "compressed": (a_pctl + b_pctl) / 2 < 0.25}


def momentum_persistence(dfW: pd.DataFrame, n: int = 6) -> int:
    """[WEEK-D] Số tuần higher-close LIÊN TIẾP (>=4 là dấu hiệu mạnh)."""
    c = dfW["close"].values.astype(float)
    if len(c) <= n:
        return 0
    count = 0
    for i in range(1, n + 1):
        if c[-i] > c[-i - 1]:
            count += 1
        else:
            break
    return count


def daily_bias(dfD: pd.DataFrame) -> Dict:
    """[DAY] Tạo bias để tầng thực thi bám theo (Daily bull → 4H pullback → 1H entry)."""
    price = float(dfD["close"].iloc[-1])
    e20 = float(ema(dfD["close"], 20).iloc[-1]); e50 = float(ema(dfD["close"], 50).iloc[-1])
    adx_d, _, _ = adx(dfD, 14)
    if price > e20 > e50 and adx_d >= 20:
        bias = "Bull"
    elif price < e20 < e50 and adx_d >= 20:
        bias = "Bear"
    else:
        bias = "Neutral / Range"
    return {"bias": bias, "adx": adx_d}


# ===========================================================================
# LAYER 1 — MARKET REGIME (+ macro hook)
# ===========================================================================
def eth_trend_from_daily(eth_daily: Optional[pd.DataFrame]) -> str:
    if eth_daily is None or len(eth_daily) < 60:
        return "N/A"
    p = float(eth_daily["close"].iloc[-1])
    e50 = float(ema(eth_daily["close"], 50).iloc[-1]); e200 = float(ema(eth_daily["close"], 200).iloc[-1]) \
        if len(eth_daily) >= 200 else e50
    return "UP" if p > e50 >= e200 else "DOWN" if p < e50 <= e200 else "FLAT"


def macro_filter(macro: Optional[Dict]) -> Dict:
    """HOOK macro. Truyền dict {dxy_trend, usdt_dom, btc_dom, funding, oi, fear_greed}.
    Nếu không có → N/A (KHÔNG bịa). Trả điều chỉnh nhỏ (-6..+6) + ghi chú."""
    if not macro:
        fg = _try_fetch_fear_greed() if USE_FEAR_GREED else None
        if fg is None:
            return {"adj": 0, "note": "N/A — cần nguồn ngoài (DXY/funding/OI/F&G/TOTAL3)", "have": False}
        macro = {"fear_greed": fg}
    adj = 0; notes = []
    fg = macro.get("fear_greed")
    if fg is not None:
        if fg <= 25: adj += 3; notes.append(f"F&G {fg} (Extreme Fear → contrarian +)")
        elif fg >= 75: adj -= 3; notes.append(f"F&G {fg} (Extreme Greed → thận trọng)")
        else: notes.append(f"F&G {fg}")
    if macro.get("dxy_trend") == "UP": adj -= 2; notes.append("DXY↑ (risk-off)")
    elif macro.get("dxy_trend") == "DOWN": adj += 2; notes.append("DXY↓ (risk-on)")
    if macro.get("funding") is not None:
        f = macro["funding"]
        if f > 0.05: adj -= 2; notes.append(f"funding cao {f:.3f}% (đòn bẩy long quá nhiệt)")
        elif f < -0.02: adj += 1; notes.append(f"funding âm {f:.3f}% (short đông)")
    return {"adj": int(clamp(adj, -6, 6)), "note": "; ".join(notes) or "trung tính", "have": True}


def _try_fetch_fear_greed() -> Optional[int]:
    try:
        d = http_get_json("https://api.alternative.me/fng/", {"limit": 1})
        return int(d["data"][0]["value"])
    except Exception:
        return None


def market_regime(btc_trend: Dict, dom: Dict, eth_trend: str, corr: float, macro: Dict) -> Dict:
    """[LAYER 1] Bối cảnh thị trường: có nên chấp nhận rủi ro không?"""
    score = 0; notes = []
    s = float(btc_trend.get("score", 0.0))
    score += 2 if s > 0.3 else -2 if s < -0.3 else 0
    notes.append(f"BTC {btc_trend.get('trend', '?')}")
    if eth_trend == "UP": score += 1
    elif eth_trend == "DOWN": score -= 1
    notes.append(f"ETH {eth_trend}")
    if dom and dom.get("state"):
        notes.append(dom["state"].replace("BTC_", "").replace("_", " ").title())
    score += macro.get("adj", 0)
    risk = "RISK-ON" if score >= 2 else "RISK-OFF" if score <= -2 else "NEUTRAL"
    return {"risk": risk, "score": score, "corr_btc": corr,
            "note": " | ".join(notes) + (f" | macro: {macro['note']}" if macro.get("have") else "")}


# ===========================================================================
# FINANCIAL SCORE (100 điểm, 6 nhóm) + INVESTMENT GRADE
# ===========================================================================
@dataclass
class FinancialScore:
    total: int
    trend_quality: int      # 25
    momentum: int           # 20
    structure: int          # 20
    liquidity: int          # 15
    volatility: int         # 10
    market_context: int     # 10
    notes: Dict[str, str] = field(default_factory=dict)


def financial_score(wk: Dict, lt: Dict, mrsi: Dict, ms: Dict, rel: Dict, dd: Dict,
                    comp: Dict, volstab: Dict, sr: Dict, sweep: str, price: float,
                    regime: Dict, eth_trend: str) -> FinancialScore:
    notes = {}
    # --- Trend Quality (25) = EMA(0-8) + slope*R²(0-9) + ADX(0-8) ---
    ema_pts = 8 if wk["aligned"] else (4 if wk["e20"] > wk["e50"] else 0)
    sl = wk["slope"]
    sl_pts = clamp(sl * 2500.0, 0, 9) * (0.5 + 0.5 * clamp(wk["r2"], 0, 1)) if sl > 0 else 0.0
    adx_pts = clamp((wk["adx"] - 15) / 25.0 * 8, 0, 8)
    tq = int(round(clamp(ema_pts + sl_pts + adx_pts, 0, 25)))
    notes["Trend Quality"] = f"EMA {'aligned' if wk['aligned'] else 'chưa'}, slope {sl:+.4f}, R² {wk['r2']:.2f}, ADX {wk['adx']:.0f}"

    # --- Momentum (20) = RSI regime(0-8) + ROC90(0-6) + relative strength(0-6) ---
    rsi_map = {"Bull (mạnh)": 8, "Bull/Neutral": 6, "Bear/Neutral": 3, "Bear (yếu)": 0, "thiếu dữ liệu": 3}
    rp = rsi_map.get(mrsi["regime"], 3)
    roc90 = rel.get("coin") or 0.0
    roc_pts = clamp(roc90 * 20, 0, 6)
    rs_btc = rel.get("vs_btc")
    rs_pts = clamp((rs_btc or 0.0) * 15, -4, 6)
    mom = int(round(clamp(rp + roc_pts + rs_pts, 0, 20)))
    notes["Momentum"] = f"RSI regime {mrsi['regime']}, ROC90 {roc90*100:+.0f}%, RS vs BTC {(rs_btc*100 if rs_btc is not None else float('nan')):+.0f}%"

    # --- Structure (20): HH/HL tốt, LH/LL xấu; BOS/CHOCH ---
    st = 10
    if ms["hh"] and ms["hl"]:
        st = 18 + (2 if "up" in ms["bos"] else 0)
    elif ms["hh"] is False and ms["hl"] is False:
        st = 3 - (2 if "down" in ms["bos"] else 0)
    if "up" in ms["choch"]:
        st += 2
    elif "down" in ms["choch"]:
        st -= 2
    st = int(round(clamp(st, 0, 20)))
    notes["Structure"] = f"{ms['structure']}, {ms['bos']}, CHOCH {ms['choch']}"

    # --- Liquidity (15): support chất lượng + đang giữ trên support + sweep ---
    liq = 7
    ns = nearest_below(sr.get("supports", []), price)
    nr = nearest_above(sr.get("resistances", []), price)
    if ns and getattr(ns, "touches", 1) >= 3:
        liq += 3
    if ns and price > ns.price:
        liq += 2
    if sweep == "Bullish sweep":
        liq += 3
    elif sweep == "Bearish sweep":
        liq -= 3
    liq = int(round(clamp(liq, 0, 15)))
    notes["Liquidity"] = (f"support {fmt_price(ns.price, infer_tick_size(price)) if ns else '—'}"
                          f"(touch {getattr(ns,'touches',0) if ns else 0}), sweep {sweep}")

    # --- Volatility (10): nén = tốt (sắp breakout); bung cực đoan = trừ ---
    vola = 5
    if comp["compressed"]:
        vola += 4
    if comp["atr_pctl"] > 0.85:
        vola -= 3
    if volstab["label"] == "ổn định":
        vola += 1
    vola = int(round(clamp(vola, 0, 10)))
    notes["Volatility"] = f"ATR pctl {comp['atr_pctl']:.2f}, BBW pctl {comp['bbw_pctl']:.2f}, {'NÉN' if comp['compressed'] else 'bình thường'}, {volstab['label']}"

    # --- Market Context (10): BTC/ETH/dominance/correlation ---
    mc = 5 + regime["score"]                     # regime.score ~ -5..+8
    if regime.get("corr_btc") == regime.get("corr_btc") and abs(regime["corr_btc"]) < 0.4:
        mc += 1                                  # ít phụ thuộc BTC → có thể chạy độc lập
    mc = int(round(clamp(mc, 0, 10)))
    notes["Market Context"] = f"{regime['risk']} ({regime['note']})"

    total = int(clamp(tq + mom + st + liq + vola + mc, 0, 100))
    return FinancialScore(total, tq, mom, st, liq, vola, mc, notes)


def investment_grade(fs: FinancialScore, dd: Dict, volstab: Dict) -> Tuple[str, str]:
    """A..D. Hạ bậc nếu rủi ro quá cao (drawdown thảm khốc / siêu đầu cơ)."""
    t = fs.total
    g = "A" if t >= 80 else "B+" if t >= 70 else "B" if t >= 60 else "C" if t >= 45 else "D"
    reasons = []
    if dd["drawdown"] < -0.85:
        g = _downgrade(g); reasons.append(f"drawdown {dd['drawdown']*100:.0f}% (rất sâu)")
    if volstab["atr_pctl"] > 0.90:
        g = _downgrade(g); reasons.append("biến động cực cao (siêu đầu cơ)")
    return g, ("; ".join(reasons) or "không hạ bậc")


# ===========================================================================
# LONG-TERM FORECAST — phân phối xác suất + vùng giá (KHÔNG phải target điểm)
# ===========================================================================
def forecast_distribution(lt: Dict, wk: Dict, ms: Dict, dd: Dict, regime: Dict) -> Dict:
    """[#6] Xác suất 12 tháng {bull, sideway, bear} — heuristic, CHƯA hiệu chỉnh."""
    dirn = lt["score"] * 4
    dirn += 10 if wk["slope"] > 0 else -10
    dirn += 6 if (ms["hh"] and ms["hl"]) else -6 if (ms["hh"] is False and ms["hl"] is False) else 0
    dirn += regime["score"] * 1.5
    dirn = float(clamp(dirn, -100, 100))
    bull = np.exp(max(0.0, dirn) / 30.0)
    bear = np.exp(max(0.0, -dirn) / 30.0)
    side = np.exp(0.9 + 0.8 * (1 - clamp(wk["r2"], 0, 1)))   # trend càng yếu (R² thấp) → sideway càng nhiều
    tot = bull + bear + side
    return {"bull": bull / tot, "sideway": side / tot, "bear": bear / tot, "dir_score": dirn}


def forecast_ranges(daily: pd.DataFrame, months=(3, 6, 12), z: float = 1.0) -> Optional[Dict]:
    """[#7] Vùng giá 3/6/12 tháng = drift hồi quy + nón biến động (±{z}σ). Kèm confidence=R².
    Giả định xu hướng gần đây tiếp diễn — KHÔNG phải lời hứa."""
    c = daily["close"].values.astype(float); n = len(c)
    if n < 60:
        return None
    look = min(365, n); y = c[-look:]; x = np.arange(look); ly = np.log(y)
    b1, b0 = np.polyfit(x, ly, 1)
    fit = b0 + b1 * x
    r2 = 1.0 - float(np.sum((ly - fit) ** 2)) / (float(np.sum((ly - ly.mean()) ** 2)) + 1e-12)
    sigma = float(np.std(np.diff(ly)))
    last = float(c[-1]); out = {"r2": r2, "sigma_daily": sigma}
    for m in months:
        h = int(round(m * 30.4))
        center = last * np.exp(b1 * h)
        band = z * sigma * np.sqrt(h)
        out[m] = {"low": center * np.exp(-band), "mid": center, "high": center * np.exp(band)}
    return out


# ===========================================================================
# BÁO CÁO
# ===========================================================================
@dataclass
class InvestmentReport:
    symbol: str
    price: float
    grade: str
    grade_reason: str
    financial: FinancialScore
    longterm: Dict
    cagr: Dict
    rel_strength: Dict
    drawdown: Dict
    vol_stability: Dict
    cycle: Dict
    monthly_structure: Dict
    monthly_rsi: Dict
    monthly_volume: Dict
    weekly_health: Dict
    weekly_compression: Dict
    momentum_persist: int
    daily_bias: Dict
    market_regime: Dict
    forecast_dist: Dict
    forecast_ranges: Optional[Dict]
    data_days: int
    warnings: List[str] = field(default_factory=list)
    # ---- v2 modules ----
    cycle_eng: Dict = field(default_factory=dict)
    mean_rev: Dict = field(default_factory=dict)
    risk_score_val: int = 0
    risk_label: str = ""
    trend_stab: Dict = field(default_factory=dict)
    scenarios_fc: Optional[Dict] = None
    grade_pillars: Dict = field(default_factory=dict)
    grade_caps: List[str] = field(default_factory=list)
    watchlist: Dict = field(default_factory=dict)
    scenario_triggers: List = field(default_factory=list)
    rs_score: float = 0.0


def build_investment_report(symbol: str, price: float, daily: pd.DataFrame,
                            dfW: pd.DataFrame, dfM: pd.DataFrame,
                            btc_daily: Optional[pd.DataFrame], eth_daily: Optional[pd.DataFrame],
                            btc_trend: Dict, dom: Dict, corr: float,
                            macro: Optional[Dict] = None) -> InvestmentReport:
    """PURE — nhận sẵn DataFrame (test offline được). Không tự fetch."""
    warns = []
    if len(dfW) < 100:
        warns.append(f"Chỉ có {len(dfW)} nến tuần (<100) → EMA100W/monthly kém tin cậy.")
    if len(dfM) < 24:
        warns.append(f"Chỉ có {len(dfM)} nến tháng (<24) → cấu trúc & RSI tháng chỉ tham khảo.")

    lt = long_term_trend(dfW, dfM)
    cagr = cagr_and_returns(daily)
    rel = relative_strength(daily, btc_daily, eth_daily, days=90)
    dd = drawdown_from_ath(daily)
    volstab = volatility_stability(dfW)
    cyc = cycle_phase(daily)
    ms = market_structure(dfM)
    mrsi = rsi_regime(dfM["close"].values)
    mvol = monthly_volume_expansion(dfM)
    wk = weekly_trend_health(dfW)
    comp = weekly_compression(dfW)
    persist = momentum_persistence(dfW, 6)
    dbias = daily_bias(daily)
    eth_tr = eth_trend_from_daily(eth_daily)
    mac = macro_filter(macro)
    regime = market_regime(btc_trend, dom, eth_tr, corr, mac)

    sr = find_support_resistance_levels(daily, num_bars=180)
    sweep = liquidity_sweep(daily, 60)

    fs = financial_score(wk, lt, mrsi, ms, rel, dd, comp, volstab, sr, sweep, price, regime, eth_tr)
    fdist = forecast_distribution(lt, wk, ms, dd, regime)
    franges = forecast_ranges(daily)
    # --- Investment Engine v2 modules ---
    cyc_eng = cycle_engine(daily, dfW)                 # [1] Market Cycle
    mr = mean_reversion(daily, dfW)                    # [4] Mean Reversion
    ts = trend_stability(wk)                           # [6] Trend Stability
    rsk = risk_score(dd, volstab, mr, wk, regime)      # [5] Risk (tách)
    sfc = scenario_forecast(daily, fdist)              # [3] Bull/Base/Bear + [9] decay
    grade, pillars, caps = combine_grade(fs.total, fs.momentum, ts["score"], rsk["score"], cyc_eng)  # [10]
    greason = "; ".join(caps) or "không hạ trần"
    wl = watchlist_triggers(grade, dbias, mr, rsk["label"], daily, sr, price)   # [11]
    sce = scenario_engine(symbol, daily, btc_daily, sr, price)                  # [13]
    rs_vals = [v for v in (rel.get("vs_btc"), rel.get("vs_eth")) if v is not None]
    rs_sc = float(np.mean(rs_vals)) if rs_vals else 0.0                         # [2]

    return InvestmentReport(symbol, price, grade, greason, fs, lt, cagr, rel, dd, volstab, cyc,
                            ms, mrsi, mvol, wk, comp, persist, dbias, regime, fdist, franges,
                            len(daily), warns,
                            cycle_eng=cyc_eng, mean_rev=mr, risk_score_val=rsk["score"],
                            risk_label=rsk["label"], trend_stab=ts, scenarios_fc=sfc,
                            grade_pillars=pillars, grade_caps=caps, watchlist=wl,
                            scenario_triggers=sce, rs_score=rs_sc)


# ===========================================================================
# FETCH (live) — dùng planner_v7; best-effort mở rộng lịch sử ngày cho Binance
# ===========================================================================
def _fetch_daily_extended(symbol: str, exchange: str, target: int = 1400) -> pd.DataFrame:
    """Lấy nến NGÀY. Binance: cố gắng phân trang lùi để có nhiều lịch sử hơn (best-effort).
    Sàn khác hoặc lỗi: rơi về 1 lần fetch 1000 nến."""
    ex = normalize_exchange(exchange)
    base = fetch_klines(symbol, map_interval(ex, "1d"), limit=1000, exchange=ex)
    if ex != "binance" or len(base) >= target:
        return base
    try:
        earliest = int(pd.Timestamp(base["open_time"].iloc[0]).timestamp() * 1000)
        rows = []
        for _ in range(2):  # tối đa thêm ~2000 nến nữa
            data = http_get_json("https://api.binance.com/api/v3/klines",
                                    {"symbol": normalize_symbol(symbol), "interval": "1d",
                                     "limit": 1000, "endTime": earliest - 1})
            if not data:
                break
            rows = data + rows
            earliest = int(data[0][0])
            if len(data) < 1000:
                break
        if rows:
            cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                    "quote_asset_volume", "num_trades", "taker_buy_base", "taker_buy_quote", "ignore"]
            extra = pd.DataFrame(rows, columns=cols)
            for c in ["open", "high", "low", "close", "volume", "quote_asset_volume"]:
                extra[c] = extra[c].astype(float)
            extra["open_time"] = pd.to_datetime(extra["open_time"], unit="ms")
            extra["close_time"] = pd.to_datetime(extra["close_time"], unit="ms")
            merged = pd.concat([extra, base], ignore_index=True).drop_duplicates("open_time")
            return merged.sort_values("open_time").reset_index(drop=True)
    except Exception:
        pass
    return base


def analyze_investment(symbol: str, exchange: str = "binance",
                       btc_daily: Optional[pd.DataFrame] = None,
                       eth_daily: Optional[pd.DataFrame] = None,
                       btc_trend: Optional[Dict] = None, dom: Optional[Dict] = None,
                       macro: Optional[Dict] = None) -> InvestmentReport:
    """Wrapper LIVE: fetch dữ liệu rồi gọi build_investment_report."""
    ex = normalize_exchange(exchange); sym = normalize_symbol(symbol)
    daily = _fetch_daily_extended(sym, ex)
    price = float(daily["close"].iloc[-1])
    dfW = _resample_ohlc(daily, "W"); dfM = _resample_ohlc(daily, "ME")
    if btc_daily is None:
        btc_daily = _fetch_daily_extended("BTCUSDT", ex)
    if eth_daily is None:
        try:
            eth_daily = _fetch_daily_extended("ETHUSDT", ex)
        except Exception:
            eth_daily = None
    if btc_trend is None:
        btc_trend = get_btc_trend(ex)
    if dom is None:
        dom = btc_dominance_proxy(ex)
    corr = rolling_corr_with_btc(daily["close"], list(btc_daily["close"].values), window=90) \
        if (sym != "BTCUSDT" and btc_daily is not None) else float("nan")
    return build_investment_report(sym, price, daily, dfW, dfM, btc_daily, eth_daily,
                                   btc_trend, dom, corr, macro)


# ===========================================================================
# RENDER
# ===========================================================================
def _bar(value: float, cap: float, width: int = 10) -> str:
    filled = int(round(clamp(value / cap, 0, 1) * width))
    return "■" * filled + "□" * (width - filled)


def _fmt_pct_opt(x: Optional[float]) -> str:
    return "—" if x is None else f"{x*100:+.1f}%"


def render_investment_text(r: InvestmentReport) -> str:
    t = infer_tick_size(r.price)
    fs = r.financial
    ce = r.cycle_eng
    lines = []
    lines.append("=" * 78)
    lines.append(f"  {r.symbol}  @ {fmt_price(r.price, t)}    INVESTMENT GRADE: {r.grade}    "
                 f"Opportunity {fs.total}/100  |  Risk {r.risk_score_val}/100 ({r.risk_label})")
    p = r.grade_pillars
    lines.append(f"  Pillars → Opportunity {p.get('Opportunity','?')} · Momentum {p.get('Momentum','?')} · "
                 f"Trend Stab {p.get('Trend Stability','?')} · Risk {p.get('Risk','?')}   "
                 f"[grade phi tuyến: {r.grade_reason}]")
    lines.append("=" * 78)

    lines.append("\n[LAYER 1] MARKET REGIME")
    lines.append(f"  {r.market_regime['risk']}  |  {r.market_regime['note']}")

    lines.append("\n[MARKET CYCLE ENGINE]")
    if ce.get("score") is not None:
        lines.append(f"  Cycle Score {ce['score']}/100 → pha: {ce['phase']}  "
                     f"(vị trí range {ce['pos']*100:.0f}%, {'>' if ce['above_ma200'] else '<'}MA200D, "
                     f"vol {'↑' if ce['vol_exp']>0.1 else '↓' if ce['vol_exp']<-0.1 else '~'})")
    else:
        lines.append(f"  {ce.get('phase','N/A')}")

    lines.append("\n[LAYER 2] LONG-TERM (Year / Month)")
    lines.append(f"  Trend dài hạn: {r.longterm['label']} (score {r.longterm['score']:+d}; {r.longterm['notes']})")
    lines.append(f"  Return: 1y {_fmt_pct_opt(r.cagr['r_1y'])} | 2y {_fmt_pct_opt(r.cagr['r_2y'])} | "
                 f"CAGR {_fmt_pct_opt(r.cagr['cagr'])} (trên {r.cagr['days']} nến ngày)")
    lines.append(f"  Relative strength 90d: vs BTC {_fmt_pct_opt(r.rel_strength['vs_btc'])} | "
                 f"vs ETH {_fmt_pct_opt(r.rel_strength['vs_eth'])}  (RS score {r.rs_score*100:+.0f}%)")
    lines.append(f"  Drawdown từ ATH: {r.drawdown['drawdown']*100:.0f}%  (ATH {fmt_price(r.drawdown['ath'], t)})")
    mr = r.mean_rev
    lines.append(f"  Mean reversion: cách EMA200 {mr['ext_ema200']*100:+.0f}%, z-score {mr['zscore']:+.1f}"
                 f"{'  ⚠️ QUÁ XA — rủi ro điều chỉnh' if mr['overextended'] else ''}")
    lines.append(f"  Volatility: {r.vol_stability['label']} (ATR% tuần pctl {r.vol_stability['atr_pctl']:.2f})")
    lines.append(f"  Monthly structure: {r.monthly_structure['structure']} | {r.monthly_structure['bos']} | "
                 f"RSI {r.monthly_rsi['rsi']:.0f} → {r.monthly_rsi['regime']}")

    lines.append("\n[LAYER 3] SWING (Week / Day)")
    lines.append(f"  Weekly trend health: slope {r.weekly_health['slope']:+.4f}, R² {r.weekly_health['r2']:.2f}, "
                 f"ADX {r.weekly_health['adx']:.0f} | Trend Stability {r.trend_stab['score']}/20")
    lines.append(f"  Weekly compression: ATR pctl {r.weekly_compression['atr_pctl']:.2f}, "
                 f"BBW pctl {r.weekly_compression['bbw_pctl']:.2f} → "
                 f"{'NÉN (sắp breakout)' if r.weekly_compression['compressed'] else 'bình thường'}")
    lines.append(f"  Momentum persistence: {r.momentum_persist} tuần higher-close | "
                 f"Daily bias: {r.daily_bias['bias']} (ADX {r.daily_bias['adx']:.0f})")

    lines.append("\n[OPPORTUNITY SCORE] 100 điểm")
    for k, cap in [("Trend Quality", 25), ("Momentum", 20), ("Structure", 20),
                   ("Liquidity", 15), ("Volatility", 10), ("Market Context", 10)]:
        val = getattr(fs, k.lower().replace(" ", "_"))
        lines.append(f"  {k:<15} {val:>3}/{cap:<3} {_bar(val, cap)}  {fs.notes.get(k, '')}")
    lines.append(f"  {'TOTAL':<15} {fs.total:>3}/100   |   RISK SCORE {r.risk_score_val}/100 ({r.risk_label})")

    fd = r.forecast_dist
    lines.append("\n[FORECAST — Bull / Base / Bear] (heuristic, chưa hiệu chỉnh; confidence giảm theo horizon)")
    lines.append(f"  Thiên hướng 12 tháng: Bull {fd['bull']*100:.0f}% | Sideway {fd['sideway']*100:.0f}% | Bear {fd['bear']*100:.0f}%")
    if r.scenarios_fc:
        sf = r.scenarios_fc
        for m in (3, 6, 12):
            g = sf[m]
            lines.append(f"  {m:>2} tháng (confidence {g['confidence']*100:.0f}%):  "
                         f"Bull {fmt_price(g['bull']['price'], t)} ({g['bull']['prob']*100:.0f}%)  |  "
                         f"Base {fmt_price(g['base']['price'], t)} ({g['base']['prob']*100:.0f}%)  |  "
                         f"Bear {fmt_price(g['bear']['price'], t)} ({g['bear']['prob']*100:.0f}%)")
    else:
        lines.append("  (thiếu dữ liệu để chiếu kịch bản)")

    wl = r.watchlist
    lines.append(f"\n[HÀNH ĐỘNG] {wl['status']}")
    for tr in wl.get("triggers", []):
        lines.append(f"  • {tr}")

    if r.scenario_triggers:
        lines.append("\n[SCENARIO ENGINE] điều kiện làm thay đổi đánh giá:")
        for s in r.scenario_triggers:
            lines.append(f"  • {s['cond']}  →  {s['dir']} {s['delta']:+d}%")

    if r.warnings:
        lines.append("\n[LƯU Ý DỮ LIỆU]")
        for w in r.warnings:
            lines.append(f"  ⚠️  {w}")
    lines.append("\n[LAYER 4] EXECUTION → chạy chế độ Execution planner (4H/1H/15m) khi Grade & Daily bias thuận lợi.")
    lines.append("Đây là công cụ hỗ trợ quyết định, KHÔNG phải lời khuyên đầu tư.")
    return "\n".join(lines)


def rank_portfolio(reports: List[InvestmentReport]) -> List[Tuple[str, int, str]]:
    """[#9] Xếp hạng danh mục theo Opportunity Score."""
    rows = [(r.symbol, r.financial.total, r.grade) for r in reports]
    return sorted(rows, key=lambda x: x[1], reverse=True)


def render_portfolio_text(reports: List[InvestmentReport],
                          btc_daily=None, eth_daily=None, dom: Optional[Dict] = None,
                          daily_map: Optional[Dict] = None) -> str:
    ranked = rank_portfolio(reports)
    out = ["\n" + "=" * 60, "  PORTFOLIO — RANKING / BREADTH / ROTATION / ALLOCATION", "=" * 60]

    out.append("\n[RANKING] (Opportunity / Grade / Risk / RS)")
    rs_sorted = sorted(reports, key=lambda r: r.rs_score, reverse=True)
    rs_rank = {r.symbol: i + 1 for i, r in enumerate(rs_sorted)}
    for i, (sym, sc, g) in enumerate(ranked, 1):
        r = next(x for x in reports if x.symbol == sym)
        out.append(f"  {i}. {sym:<12} Opp {sc:>3}/100  grade {g:<3}  "
                   f"Risk {r.risk_score_val:>3}({r.risk_label})  RS#{rs_rank[sym]} ({r.rs_score*100:+.0f}%)")

    if daily_map is not None:
        br = market_breadth(daily_map, btc_daily, eth_daily)     # [#7]
        out.append(f"\n[BREADTH] {br['pct_above_ma50']*100:.0f}% ({br['n']} tài sản) trên MA50 → {br['tone']}")
        out.append(f"  ({br['note']})")

    rot = capital_rotation(btc_daily, eth_daily, dom, reports)   # [#8]
    out.append(f"\n[CAPITAL ROTATION] {rot['stage']}")
    if rot["note"]:
        out.append(f"  {rot['note']}")

    regime = reports[0].market_regime if reports else {"risk": "NEUTRAL"}
    alloc = portfolio_allocation(reports, regime)               # [#12]
    out.append(f"\n[PORTFOLIO ALLOCATION] (regime {regime['risk']} → tiền mặt đệm; score-weighted, risk-adjusted)")
    for sym, w in sorted(alloc.items(), key=lambda kv: kv[1], reverse=True):
        if w > 0:
            out.append(f"  {sym:<10} {w:>5.1f}%")
    out.append("  Lưu ý: phân bổ heuristic, KHÔNG phải khuyến nghị đầu tư.")
    return "\n".join(out)



# ###########################################################################
# ###############   INVESTMENT ENGINE v2 — MODULE TÀI CHÍNH MỚI   ############
# ###########################################################################

# ---- [1] MARKET CYCLE ENGINE (Cycle Score 0-100 + pha) --------------------
def cycle_engine(daily: pd.DataFrame, dfW: pd.DataFrame) -> Dict:
    """Cycle Score 0-100 = Price Position + Recovery(drawdown) + Trend Quality +
    Volume Expansion + ADX. Phân pha Accumulation→Early Bull→Expansion→Late Bull
    →Distribution→Markdown. Heuristic (chưa calibrate)."""
    close = daily["close"]; n = len(close)
    if n < 210:
        return {"score": None, "phase": "Chưa đủ dữ liệu", "note": f"cần ~210 nến ngày, có {n}"}
    look = min(n, 730); win = daily.tail(look)
    hi = float(win["high"].max()); lo = float(win["low"].min()); price = float(close.iloc[-1])
    pos = (price - lo) / ((hi - lo) + 1e-9)
    ma200 = float(close.rolling(200).mean().iloc[-1]); above = price >= ma200
    ath = float(close.cummax().iloc[-1]); dd = price / ath - 1.0
    recovery = clamp(1 + dd, 0, 1)
    proj = _loglin(dfW["close"].tail(104).values) if len(dfW) >= 8 else None
    r2 = proj["r2"] if proj else 0.0; slope = proj["slope"] if proj else 0.0
    trend_up = (clamp(slope * 2500, 0, 1) * clamp(r2, 0, 1)) if slope > 0 else 0.0
    adx_w, _, _ = adx(dfW, 14) if len(dfW) >= 20 else (0.0, 0.0, 0.0)
    vnow = float(daily["quote_asset_volume"].tail(30).mean())
    vbase = float(daily["quote_asset_volume"].tail(180).head(150).mean()) or 1e-9
    vol_exp = clamp(vnow / vbase - 1, -1, 1)
    score = 100 * (0.34 * pos + 0.24 * recovery + 0.22 * trend_up
                   + 0.10 * clamp((vol_exp + 1) / 2, 0, 1) + 0.10 * clamp((adx_w - 10) / 30, 0, 1))
    score = float(clamp(score, 0, 100))
    weakening = pos > 0.80 and (slope <= 0 or vol_exp < -0.10)
    recent = float(close.iloc[-1] / close.iloc[-42] - 1.0) if n > 42 else 0.0
    if (not above) and slope < 0 and dd < -0.15 and pos < 0.50:
        phase = "Markdown / Bear"
    elif score < 25:
        phase = "Accumulation"
    elif score < 45:
        phase = "Early Bull"
    elif score < 70:
        phase = "Expansion (Markup)"
    elif weakening or score > 88:
        phase = "Distribution"
    else:
        phase = "Late Bull"
    return {"score": round(score), "phase": phase, "pos": pos, "above_ma200": above,
            "drawdown": dd, "vol_exp": vol_exp, "r2": r2, "adx": adx_w, "recent_6w": recent}


# ---- [4] MEAN REVERSION SCORE ---------------------------------------------
def mean_reversion(daily: pd.DataFrame, dfW: pd.DataFrame) -> Dict:
    """Quá xa EMA200 (ngày) / MA52 (tuần) + z-score → rủi ro điều chỉnh cao."""
    close = daily["close"]; price = float(close.iloc[-1])
    ema200 = float(ema(close, 200).iloc[-1]) if len(close) >= 200 else float(ema(close, min(len(close)-1, 100)).iloc[-1])
    ext = price / ema200 - 1.0 if ema200 > 0 else 0.0
    ma52 = float(dfW["close"].rolling(52).mean().iloc[-1]) if len(dfW) >= 52 else float(dfW["close"].mean())
    ext_w = price / ma52 - 1.0 if ma52 > 0 else 0.0
    mu = float(close.tail(100).mean()); sd = float(close.tail(100).std()) or 1e-9
    z = (price - mu) / sd
    overext = ext > 0.60 or z > 2.5
    penalty = float(clamp((ext - 0.30) * 30, 0, 10) + (5 if z > 2.5 else 0))
    return {"ext_ema200": ext, "ext_ma52": ext_w, "zscore": z, "overextended": overext, "penalty": penalty}


# ---- [6] TREND STABILITY (0-20) -------------------------------------------
def trend_stability(wk: Dict) -> Dict:
    ts = clamp(wk["r2"] * 18, 0, 18) + (2 if wk["adx"] >= 25 else 0)
    return {"score": int(round(clamp(ts, 0, 20))), "r2": wk["r2"], "adx": wk["adx"]}


# ---- [5] RISK SCORE (tách khỏi Opportunity) -------------------------------
def risk_score(dd: Dict, volstab: Dict, mr: Dict, wk: Dict, regime: Dict) -> Dict:
    """0-100, CÀNG CAO CÀNG RỦI RO. Gồm: biến động, quá mua, kém bền xu hướng,
    bối cảnh risk-off, drawdown gần chết."""
    rk = 0.0
    rk += clamp(volstab["atr_pctl"] * 30, 0, 30)
    rk += mr["penalty"] * 1.5
    rk += clamp((0.5 - wk["r2"]) * 30, 0, 15)
    rk += 12 if regime["risk"] == "RISK-OFF" else 5 if regime["risk"] == "NEUTRAL" else 0
    if dd["drawdown"] < -0.85:
        rk += 10
    rk = int(round(clamp(rk, 0, 100)))
    label = "Thấp" if rk < 35 else "Trung bình" if rk < 60 else "Cao" if rk < 80 else "Rất cao"
    return {"score": rk, "label": label}


# ---- [9] CONFIDENCE DECAY --------------------------------------------------
_DECAY = {1: 0.82, 3: 0.70, 6: 0.61, 12: 0.52}


def confidence_decay(months: int) -> float:
    if months in _DECAY:
        return _DECAY[months]
    return float(clamp(0.90 - 0.13 * np.log2(months + 1), 0.40, 0.90))


# ---- [3] SCENARIO FORECAST (Bull / Base / Bear + xác suất) -----------------
def scenario_forecast(daily: pd.DataFrame, fdist: Dict, months=(3, 6, 12)) -> Optional[Dict]:
    """Thay dải giá đơn: mỗi horizon có Base (drift) / Bull (+1.5σ) / Bear (-1.5σ)
    kèm XÁC SUẤT (kéo về Base ở horizon ngắn) và CONFIDENCE (decay theo thời gian)."""
    c = daily["close"].values.astype(float); n = len(c)
    if n < 60:
        return None
    look = min(365, n); y = c[-look:]; x = np.arange(look); ly = np.log(y)
    b1, b0 = np.polyfit(x, ly, 1)
    fit = b0 + b1 * x
    r2 = 1.0 - float(np.sum((ly - fit) ** 2)) / (float(np.sum((ly - ly.mean()) ** 2)) + 1e-12)
    sigma = float(np.std(np.diff(ly))); last = float(c[-1])
    pull = {3: 0.55, 6: 0.30, 12: 0.0}
    out = {"r2": r2, "sigma_daily": sigma}
    for m in months:
        h = int(round(m * 30.4)); band = 1.5 * sigma * np.sqrt(h)
        base = last * np.exp(b1 * h)
        pl = pull.get(m, 0.0)
        p_bull = fdist["bull"] * (1 - pl); p_bear = fdist["bear"] * (1 - pl)
        p_base = 1 - p_bull - p_bear
        out[m] = {"bull": {"price": base * np.exp(band), "prob": p_bull},
                  "base": {"price": base, "prob": p_base},
                  "bear": {"price": base * np.exp(-band), "prob": p_bear},
                  "confidence": confidence_decay(m)}
    return out


# ---- [10] NON-LINEAR GRADE (kết hợp trụ, không cộng tuyến tính) ------------
GRADE_POINTS = {"A": 4.3, "B+": 3.3, "B": 3.0, "B-": 2.5, "C": 2.0, "D": 1.0}


def _score_to_letter(s: float) -> str:
    return "A" if s >= 80 else "B+" if s >= 70 else "B" if s >= 60 else "B-" if s >= 52 else "C" if s >= 45 else "D"


def _risk_to_letter(rk: float) -> str:   # rủi ro thấp = hạng cao
    return "A" if rk < 25 else "B+" if rk < 40 else "B" if rk < 55 else "B-" if rk < 68 else "C" if rk < 80 else "D"


def _points_to_letter(p: float) -> str:
    return "A" if p >= 3.9 else "B+" if p >= 3.2 else "B" if p >= 2.75 else "B-" if p >= 2.3 else "C" if p >= 1.6 else "D"


def combine_grade(opp_total: int, mom_pts: int, trend_stab: int, risk_sc: int, cycle: Dict) -> Tuple[str, Dict, List[str]]:
    opp_l = _score_to_letter(opp_total)
    mom_l = _score_to_letter(mom_pts * 5)
    ts_l = _score_to_letter(trend_stab * 5)
    risk_l = _risk_to_letter(risk_sc)
    pts = (0.42 * GRADE_POINTS[opp_l] + 0.18 * GRADE_POINTS[mom_l]
           + 0.15 * GRADE_POINTS[ts_l] + 0.25 * GRADE_POINTS[risk_l])
    g = _points_to_letter(pts); caps = []
    if risk_l == "D" and GRADE_POINTS[g] > GRADE_POINTS["C"]:
        g = "C"; caps.append("Risk = D → trần hạng C (Opportunity cao cũng không mua)")
    if cycle and cycle.get("phase") == "Distribution" and GRADE_POINTS[g] > GRADE_POINTS["B-"]:
        g = "B-"; caps.append("Pha Distribution → hạ trần B-")
    pillars = {"Opportunity": opp_l, "Momentum": mom_l, "Trend Stability": ts_l, "Risk": risk_l}
    return g, pillars, caps


# ---- [11] WATCHLIST ENGINE ------------------------------------------------
def watchlist_triggers(grade: str, dbias: Dict, mr: Dict, risk_lbl: str,
                       daily: pd.DataFrame, sr: Dict, price: float) -> Dict:
    buy_now = (GRADE_POINTS.get(grade, 1) >= GRADE_POINTS["B"] and dbias["bias"] == "Bull"
               and not mr["overextended"] and risk_lbl not in ("Rất cao",))
    trig = []
    if not buy_now:
        if dbias["bias"] != "Bull":
            trig.append(f"Chờ Daily bias chuyển Bull (hiện {dbias['bias']})")
        rsi_d = float(rsi(daily["close"], 14).iloc[-1])
        if rsi_d > 45:
            trig.append(f"Chờ Daily RSI < 42 (hiện {rsi_d:.0f})")
        ns = nearest_below(sr.get("supports", []), price)
        if ns:
            trig.append(f"Chờ giá về vùng hỗ trợ {fmt_price(ns.price, infer_tick_size(price))}")
        if mr["overextended"]:
            trig.append(f"Đang quá xa EMA200 ({mr['ext_ema200']*100:+.0f}%) — chờ mean-reversion")
    return {"status": "MUA / TÍCH LUỸ" if buy_now else "WATCHLIST — chưa đẹp", "buy_now": buy_now, "triggers": trig}


# ---- [13] SCENARIO ENGINE (điều kiện làm thay đổi đánh giá) ----------------
def scenario_engine(symbol: str, daily: pd.DataFrame, btc_daily: Optional[pd.DataFrame],
                    sr: Dict, price: float) -> List[Dict]:
    sc = []
    t = infer_tick_size(price)
    if btc_daily is not None and len(btc_daily) >= 200:
        bprice = float(btc_daily["close"].iloc[-1]); bema = float(ema(btc_daily["close"], 200).iloc[-1])
        blow = recent_swing_low(btc_daily, 90)
        if bprice > bema:
            sc.append({"cond": f"BTC đang > EMA200D ({fmt_price(bema, infer_tick_size(bprice))})", "dir": "Bull", "delta": +12})
        else:
            sc.append({"cond": f"BTC đang < EMA200D ({fmt_price(bema, infer_tick_size(bprice))})", "dir": "Bear", "delta": +12})
        sc.append({"cond": f"Nếu BTC mất {fmt_price(blow, infer_tick_size(bprice))} (swing low)", "dir": "Bear", "delta": +18})
    nr = nearest_above(sr.get("resistances", []), price); ns = nearest_below(sr.get("supports", []), price)
    if nr:
        sc.append({"cond": f"Nếu {symbol} reclaim {fmt_price(nr.price, t)} (kháng cự gần)", "dir": "Bull", "delta": +10})
    if ns:
        sc.append({"cond": f"Nếu {symbol} thủng {fmt_price(ns.price, t)} (hỗ trợ gần)", "dir": "Bear", "delta": +15})
    return sc


# ---- [7] MARKET BREADTH (trên tập coin phân tích + BTC/ETH) ----------------
def market_breadth(daily_map: Dict[str, pd.DataFrame], btc_daily, eth_daily) -> Dict:
    """% coin đang > MA50 & xu hướng lên. TOTAL3/toàn thị trường cần nguồn ngoài."""
    universe = dict(daily_map)
    if btc_daily is not None: universe["BTC"] = btc_daily
    if eth_daily is not None: universe["ETH"] = eth_daily
    up = 0; tot = 0
    for _, d in universe.items():
        if d is None or len(d) < 60:
            continue
        tot += 1
        p = float(d["close"].iloc[-1]); ma50 = float(d["close"].rolling(50).mean().iloc[-1])
        if p > ma50:
            up += 1
    pct_up = (up / tot) if tot else 0.0
    tone = "khoẻ" if pct_up >= 0.66 else "yếu" if pct_up <= 0.34 else "phân hoá"
    return {"pct_above_ma50": pct_up, "n": tot, "tone": tone,
            "note": "TOTAL3/toàn-thị-trường cần nguồn ngoài (đây là breadth trên tập đang xét)"}


# ---- [8] CAPITAL ROTATION -------------------------------------------------
def capital_rotation(btc_daily, eth_daily, dom: Dict, reports: List) -> Dict:
    stage = "Không rõ / trung tính"; notes = []
    if btc_daily is not None and eth_daily is not None and len(eth_daily) > 60 and len(btc_daily) > 60:
        m = min(len(btc_daily), len(eth_daily))
        ratio = (eth_daily["close"].values[-m:] / btc_daily["close"].values[-m:])
        rp = _loglin(ratio[-90:]) if m >= 90 else None
        eth_btc_up = bool(rp and rp["slope"] > 0)
        notes.append(f"ETH/BTC {'tăng' if eth_btc_up else 'giảm/ngang'}")
        dom_state = (dom or {}).get("state", "")
        dom_down = "DOWN" in dom_state
        alts_out = (sum(1 for r in reports if getattr(r, "rs_score", 0) and r.rs_score > 0) / len(reports)) if reports else 0.0
        if dom_down and eth_btc_up:
            stage = "ETH/Alt rotation — vốn rời BTC"
        elif "UP" in dom_state:
            stage = "BTC-led — vốn về BTC"
        elif alts_out > 0.6:
            stage = "Alt season — vốn xuống mid/small cap"
        notes.append(f"BTC.D {dom_state or 'n/a'}, alts outperform {alts_out*100:.0f}%")
    return {"stage": stage, "note": " | ".join(notes)}


# ---- [12] PORTFOLIO ALLOCATION --------------------------------------------
def portfolio_allocation(reports: List, regime: Dict) -> Dict:
    cash = 0.40 if regime["risk"] == "RISK-OFF" else 0.25 if regime["risk"] == "NEUTRAL" else 0.12
    raw = {}
    for r in reports:
        opp = r.financial.total; risk = r.risk_score_val
        eligible = GRADE_POINTS.get(r.grade, 1) >= GRADE_POINTS["B-"] and r.risk_label != "Rất cao"
        raw[r.symbol] = max(0.0, opp * (1 - risk / 100.0)) if eligible else 0.0
    s = sum(raw.values())
    invest = 1 - cash
    alloc = {sym: (w / s * invest if s > 0 else 0.0) for sym, w in raw.items()}
    if s <= 0:
        cash = 1.0
    alloc["CASH"] = cash
    return {sym: round(w * 100, 1) for sym, w in alloc.items()}


# ###########################################################################
# ###############   MAIN HỢP NHẤT (Execution | Investment)   #################
# ###########################################################################
def investment_main():
    print("\n=== INVESTMENT ANALYSIS (engine v2) ===")
    print("Trả lời: (1) có nên SỞ HỮU dài hạn? (2) có phải lúc TÍCH LUỸ? (3) điểm vào ngắn hạn?")
    print("Điểm/grade/xác suất là HEURISTIC tới khi backtest; macro (DXY/funding/OI/F&G/TOTAL3) là hook, mặc định N/A.")

    print("\nSelect Exchange:  1) Binance   2) MEXC   3) Bybit")
    ex_raw = input("Your choice [default 1]: ").strip() or "1"
    exchange = {"1": "binance", "2": "mexc", "3": "bybit"}.get(ex_raw, normalize_exchange(ex_raw))

    print("\nNhập tối đa 5 coin (vd '1,2,3' hoặc 'BTC,ETH,SOL'):")
    print("Menu: 1) BTCUSDT 2) ETHUSDT 3) SOLUSDT 4) BNBUSDT 5) XRPUSDT")
    menu = {"1": "BTCUSDT", "2": "ETHUSDT", "3": "SOLUSDT", "4": "BNBUSDT", "5": "XRPUSDT"}
    raw = input("Choice(s): ").strip()
    symbols = []
    for c in [x.strip() for x in raw.split(",")][:5]:
        if c:
            symbols.append(menu.get(c, normalize_symbol(c)))
    if not symbols:
        symbols = ["BTCUSDT"]

    print("\nĐang tải dữ liệu tham chiếu (BTC/ETH/regime)...")
    try:
        btc_daily = _fetch_daily_extended("BTCUSDT", exchange)
        eth_daily = _fetch_daily_extended("ETHUSDT", exchange)
        btc_trend = get_btc_trend(exchange); dom = btc_dominance_proxy(exchange)
    except Exception as e:
        print(f"Lỗi tải tham chiếu: {e}")
        return

    reports = []; daily_map = {}
    for sym in symbols:
        try:
            print(f"\n>>> Phân tích {sym} ...")
            daily = _fetch_daily_extended(sym, exchange)
            price = float(daily["close"].iloc[-1])
            dfW = _resample_ohlc(daily, "W"); dfM = _resample_ohlc(daily, "ME")
            corr = rolling_corr_with_btc(daily["close"], list(btc_daily["close"].values), window=90) \
                if sym != "BTCUSDT" else float("nan")
            r = build_investment_report(sym, price, daily, dfW, dfM, btc_daily, eth_daily,
                                        btc_trend, dom, corr)
            reports.append(r); daily_map[sym] = daily
            print(render_investment_text(r))
        except Exception as e:
            print(f"  Lỗi phân tích {sym}: {e}")

    if reports:
        print(render_portfolio_text(reports, btc_daily, eth_daily, dom, daily_map))


def main():
    print("=" * 60)
    print("  CRYPTO PLANNER v8 — Execution + Investment (hợp nhất 1 file)")
    print("=" * 60)
    print("Chọn chế độ:")
    print("  1) Execution planner  — 2-way setup 4H/1H/15m (engine v7: regime/RR/p_win)")
    print("  2) Investment analysis — Cycle/Grade/Forecast/Portfolio (engine v2)")
    mode = input("Mode [default 1]: ").strip() or "1"
    if mode == "2":
        investment_main()
    else:
        execution_main()


# ###########################################################################
# ###########  WALK-FORWARD CALIBRATION (đã gộp vào v9)  #####################
# ###########################################################################
MODEL_PATH = "forecast_model.pkl"
WEIGHTS_PATH = "adaptive_weights.json"

FEATURES = ["lt_score", "wk_slope", "wk_r2", "wk_adx", "cycle", "persist",
            "rs_btc", "drawdown", "mr_z", "mr_ext", "atr_pctl", "bbw_pctl",
            "struct", "ret_30d", "ret_90d"]


# ===========================================================================
# Helpers an toàn số liệu (đề xuất 2.5: NaN/Inf)
# ===========================================================================
def safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


# ===========================================================================
# DATA QUALITY SCORE (biết khi nào KHÔNG nên tự tin)
# ===========================================================================
def data_quality_score(daily: pd.DataFrame, dfW: pd.DataFrame, dfM: pd.DataFrame,
                       btc: Optional[pd.DataFrame], eth: Optional[pd.DataFrame]) -> Dict:
    comp = {}
    comp["daily_history"] = clamp01(len(daily) / 1000.0)          # ~2.7y = 100%
    comp["weekly_bars"] = clamp01(len(dfW) / 104.0)               # 2y tuần
    comp["monthly_bars"] = clamp01(len(dfM) / 24.0)               # 2y tháng
    nan_frac = float(daily[["open", "high", "low", "close", "quote_asset_volume"]].isna().mean().mean())
    comp["completeness"] = clamp01(1 - nan_frac)
    comp["btc_ref"] = 1.0 if (btc is not None and len(btc) > 200) else 0.0
    comp["eth_ref"] = 1.0 if (eth is not None and len(eth) > 200) else 0.0
    score = 100 * (0.30 * comp["daily_history"] + 0.20 * comp["weekly_bars"]
                   + 0.15 * comp["monthly_bars"] + 0.20 * comp["completeness"]
                   + 0.075 * comp["btc_ref"] + 0.075 * comp["eth_ref"])
    score = int(round(score))
    warn = score < 70
    return {"score": score, "components": {k: round(v, 2) for k, v in comp.items()},
            "warn": warn,
            "note": "⚠ Data Quality < 70% → kết quả chỉ mang tính tham khảo, không nên tự tin cao"
            if warn else "Data Quality đủ tốt"}


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


# ===========================================================================
# ĐẶC TRƯNG tại mốc as-of t (CHỈ dùng dữ liệu ≤ t — không nhìn trộm)
# ===========================================================================
def _struct_code(ms: Dict) -> int:
    s = ms.get("structure", "")
    if "uptrend" in s:
        return 1
    if "downtrend" in s:
        return -1
    return 0


def _compute_features(d: pd.DataFrame, b: Optional[pd.DataFrame], e: Optional[pd.DataFrame]) -> Optional[Dict]:
    """15 đặc trưng + hướng/return kỳ vọng của engine, từ dữ liệu ĐÃ cắt sẵn (≤ as-of)."""
    dfW = _resample_ohlc(d, "W"); dfM = _resample_ohlc(d, "ME")
    if len(dfW) < 30 or len(dfM) < 8:
        return None
    lt = long_term_trend(dfW, dfM)
    wk = weekly_trend_health(dfW)
    cyc = cycle_engine(d, dfW)
    comp = weekly_compression(dfW)
    mr = mean_reversion(d, dfW)
    ms = market_structure(dfM)
    rel = relative_strength(d, b, e, days=90)
    dd = drawdown_from_ath(d)
    c = d["close"].values.astype(float)
    ret30 = safe_float(c[-1] / c[-31] - 1) if len(c) > 31 else 0.0
    ret90 = safe_float(c[-1] / c[-91] - 1) if len(c) > 91 else 0.0
    proj = _loglin(c[-365:]) if len(c) >= 60 else None
    slope_d = proj["slope"] if proj else 0.0
    return {
        "lt_score": safe_float(lt["score"]), "wk_slope": safe_float(wk["slope"]),
        "wk_r2": safe_float(wk["r2"]), "wk_adx": safe_float(wk["adx"]),
        "cycle": safe_float(cyc.get("score") or 50), "persist": float(momentum_persistence(dfW)),
        "rs_btc": safe_float(rel.get("vs_btc")), "drawdown": safe_float(dd["drawdown"]),
        "mr_z": safe_float(mr["zscore"]), "mr_ext": safe_float(mr["ext_ema200"]),
        "atr_pctl": safe_float(comp["atr_pctl"], 0.5), "bbw_pctl": safe_float(comp["bbw_pctl"], 0.5),
        "struct": float(_struct_code(ms)), "ret_30d": ret30, "ret_90d": ret90,
        "_slope_d": slope_d, "_base_dir": int(np.sign(0.5 * lt["score"] + 10 * np.sign(wk["slope"]) + 5 * _struct_code(ms))),
    }


def _features_asof(daily: pd.DataFrame, btc: Optional[pd.DataFrame],
                   eth: Optional[pd.DataFrame], t: int, horizon: int) -> Optional[Dict]:
    """Đặc trưng dùng daily[:t+1]; NHÃN dùng close ở t+horizon (không nhìn trộm)."""
    if t < 260 or t + horizon >= len(daily):
        return None
    f = _compute_features(daily.iloc[:t + 1],
                          btc.iloc[:t + 1] if btc is not None else None,
                          eth.iloc[:t + 1] if eth is not None else None)
    if f is None:
        return None
    pred_ret = safe_float(math.exp(f["_slope_d"] * horizon) - 1)
    now = safe_float(daily["close"].iloc[t]); future = safe_float(daily["close"].iloc[t + horizon])
    actual_ret = safe_float(future / now - 1) if now > 0 else 0.0
    out = {k: v for k, v in f.items() if not k.startswith("_")}
    out.update({"asof_idx": t, "actual_ret": actual_ret, "up": int(actual_ret > 0),
                "base_dir": f["_base_dir"], "pred_ret": pred_ret})
    return out


def _features_current(daily: pd.DataFrame, btc: Optional[pd.DataFrame],
                      eth: Optional[pd.DataFrame]) -> Optional[Dict]:
    """Đặc trưng tại NẾN CUỐI để dự báo tương lai (không có nhãn)."""
    f = _compute_features(daily, btc, eth)
    return {k: v for k, v in f.items() if not k.startswith("_")} if f else None


def build_walkforward_dataset(daily: pd.DataFrame, btc=None, eth=None,
                              horizon: int = 45, step: int = 7) -> pd.DataFrame:
    rows = []
    t = 260
    while t + horizon < len(daily):
        f = _features_asof(daily, btc, eth, t, horizon)
        if f is not None:
            rows.append(f)
        t += step
    return pd.DataFrame(rows)


# ===========================================================================
# EXPANDING-WINDOW OUT-OF-SAMPLE (huấn luyện quá khứ xa → đo đoạn sau)
# ===========================================================================
def walkforward_validate(df: pd.DataFrame, n_folds: int = 5) -> Dict:
    if not SK_OK:
        return {"error": "Cần scikit-learn để chạy calibration."}
    if len(df) < 40:
        return {"error": f"Chỉ có {len(df)} mẫu (<40) — cần lịch sử dài hơn hoặc step nhỏ hơn."}
    df = df.sort_values("asof_idx").reset_index(drop=True)
    X = df[FEATURES].values.astype(float); y = df["up"].values.astype(int)
    yr = df["actual_ret"].values.astype(float)
    n = len(df); fold = n // (n_folds + 1)
    oos_p, oos_y, oos_predret, oos_actret, idxs = [], [], [], [], []
    for i in range(1, n_folds + 1):
        tr_end = fold * i; te_end = min(fold * (i + 1), n)
        if te_end - tr_end < 3 or tr_end < 10:
            continue
        Xtr, ytr = X[:tr_end], y[:tr_end]
        Xte, yte = X[tr_end:te_end], y[tr_end:te_end]
        if len(np.unique(ytr)) < 2:
            continue
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=1000, C=0.5).fit(sc.transform(Xtr), ytr)
        p = clf.predict_proba(sc.transform(Xte))[:, 1]
        rg = Ridge(alpha=5.0).fit(sc.transform(Xtr), yr[:tr_end])
        pr = rg.predict(sc.transform(Xte))
        oos_p.extend(p); oos_y.extend(yte); oos_predret.extend(pr)
        oos_actret.extend(yr[tr_end:te_end]); idxs.extend(range(tr_end, te_end))
    if len(oos_y) < 5:
        return {"error": "Không đủ mẫu OOS để đánh giá."}
    oos_p = np.array(oos_p); oos_y = np.array(oos_y)
    oos_predret = np.array(oos_predret); oos_actret = np.array(oos_actret)
    model_hit = float(((oos_p > 0.5).astype(int) == oos_y).mean())
    base = df.iloc[idxs]
    base_hit = float(((base["base_dir"].values > 0).astype(int) == oos_y).mean())
    base_rate = float(oos_y.mean())
    majority_hit = max(base_rate, 1 - base_rate)     # baseline "luôn đoán lớp phổ biến"
    brier = float(np.mean((oos_p - oos_y) ** 2))
    naive_brier = float(np.mean((oos_y.mean() - oos_y) ** 2))
    dir_ret_hit = float((np.sign(oos_predret) == np.sign(oos_actret)).mean())
    ret_mae = float(np.mean(np.abs(oos_predret - oos_actret)))
    return {"n_samples": int(n), "n_oos": int(len(oos_y)), "base_rate_up": base_rate,
            "majority_hit": majority_hit, "edge": model_hit - majority_hit,
            "model_dir_hit": model_hit, "engine_dir_hit": base_hit,
            "brier": brier, "naive_brier": naive_brier,
            "skill": float(1 - brier / (naive_brier + 1e-9)),
            "ret_dir_hit": dir_ret_hit, "ret_mae": ret_mae}


# ===========================================================================
# ADAPTIVE WEIGHTS — hệ số tự điều chỉnh theo lift đo được (explainability)
# ===========================================================================
def fit_adaptive_weights(df: pd.DataFrame) -> Dict:
    if not SK_OK or len(df) < 40:
        return {}
    df = df.sort_values("asof_idx")
    X = df[FEATURES].values.astype(float); y = df["up"].values.astype(int)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=1000, C=0.5).fit(sc.transform(X), y)
    coef = clf.coef_[0]
    absum = np.sum(np.abs(coef)) + 1e-9
    out = {}
    for i, f in enumerate(FEATURES):
        col = df[f].values.astype(float)
        # lift đơn biến: chênh lệch win-rate nhóm cao vs thấp (theo trung vị)
        med = np.median(col); hi = y[col > med]; lo = y[col <= med]
        lift = (hi.mean() - lo.mean()) * 100 if (len(hi) and len(lo)) else 0.0
        out[f] = {"coef": round(float(coef[i]), 3),
                  "weight": round(float(abs(coef[i]) / absum), 3),
                  "lift_pct": round(float(lift), 1)}
    return out


def fit_forecast_model(df: pd.DataFrame) -> Optional[Dict]:
    """Huấn luyện trên TOÀN lịch sử → logistic + isotonic (xác suất đã hiệu chỉnh)."""
    if not SK_OK or len(df) < 40:
        return None
    df = df.sort_values("asof_idx")
    X = df[FEATURES].values.astype(float); y = df["up"].values.astype(int)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=1000, C=0.5).fit(sc.transform(X), y)
    raw = clf.predict_proba(sc.transform(X))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
    return {"scaler": sc, "logit": clf, "iso": iso, "features": FEATURES}


def save_model(model: Dict, path: str = MODEL_PATH) -> None:
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: str = MODEL_PATH) -> Optional[Dict]:
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def predict_up(model: Dict, feats: Dict) -> float:
    x = np.array([[safe_float(feats.get(f)) for f in model["features"]]])
    raw = model["logit"].predict_proba(model["scaler"].transform(x))[:, 1][0]
    return float(model["iso"].predict([raw])[0])


# ===========================================================================
# REPORT
# ===========================================================================
def walkforward_report_text(symbol: str, res: Dict, weights: Dict, dq: Dict, horizon: int) -> str:
    L = ["=" * 74, f"  WALK-FORWARD CALIBRATION — {symbol}  (horizon {horizon} ngày)", "=" * 74]
    L.append(f"\n[DATA QUALITY] {dq['score']}/100  ({dq['note']})")
    L.append("  " + " ".join(f"{k}:{v}" for k, v in dq["components"].items()))
    if "error" in res:
        L.append(f"\n[KẾT QUẢ] {res['error']}")
        return "\n".join(L)
    L.append(f"\n[OUT-OF-SAMPLE ACCURACY]  (n_oos={res['n_oos']} dự đoán CHƯA thấy khi train)")
    L.append(f"  Hướng đúng (model)      : {res['model_dir_hit']*100:.1f}%")
    L.append(f"  vs baseline luôn-đoán-lớp-phổ-biến: {res['majority_hit']*100:.1f}%  "
             f"→ EDGE {res['edge']*100:+.1f}%  ({'CÓ edge' if res['edge']>0.03 else 'chưa rõ edge'})")
    L.append(f"  vs engine heuristic     : {res['engine_dir_hit']*100:.1f}%   (base-rate up {res['base_rate_up']*100:.0f}%)")
    L.append(f"  Forecast return: hướng đúng {res['ret_dir_hit']*100:.1f}% | sai số |return| TB {res['ret_mae']*100:.1f}%")
    L.append(f"  Brier {res['brier']:.3f} (naive {res['naive_brier']:.3f}); xác suất raw chưa hiệu chỉnh trong OOS "
             f"→ ưu tiên nhìn EDGE hướng hơn Brier khi mẫu ít")
    if weights:
        L.append("\n[ADAPTIVE WEIGHTS] hệ số tự điều chỉnh theo lift (chỉ báo nào TẠO giá trị):")
        ranked = sorted(weights.items(), key=lambda kv: abs(kv[1]["lift_pct"]), reverse=True)
        for f, w in ranked[:8]:
            L.append(f"  {f:<10} weight {w['weight']:.2f}  lift {w['lift_pct']:+.1f}%  (coef {w['coef']:+.2f})")
    L.append("\nLưu ý: walk-forward đo edge QUÁ KHỨ (đã trừ nhìn trộm), KHÔNG đảm bảo tương lai. "
             "Không phải lời khuyên đầu tư.")
    return "\n".join(L)


# ===========================================================================
# LIVE wrapper
# ===========================================================================


# ###########################################################################
# ######  V9: PHÂN TÍCH + TỰ HIỆU CHỈNH — so sánh TRƯỚC vs SAU  ##############
# ###########################################################################
def _heuristic_pup(dir_score: float) -> float:
    """P(giá tăng) heuristic từ dir_score của forecast_distribution (chưa hiệu chỉnh)."""
    return 1.0 / (1.0 + math.exp(-safe_float(dir_score) / 25.0))


def analyze_with_calibration(symbol: str, exchange: str = "binance",
                             horizon: int = 45, step: int = 7) -> Dict:
    """Chạy 1 lượt: (A) kết quả CŨ (heuristic) + báo cáo đầu tư v8,
    (B) KIỂM CHỨNG walk-forward trên chính lịch sử coin, (C) kết quả MỚI đã hiệu chỉnh hệ số."""
    ex = normalize_exchange(exchange); sym = normalize_symbol(symbol)
    daily = _fetch_daily_extended(sym, ex)
    btc = _fetch_daily_extended("BTCUSDT", ex)
    try:
        eth = _fetch_daily_extended("ETHUSDT", ex)
    except Exception:
        eth = None
    dfW = _resample_ohlc(daily, "W"); dfM = _resample_ohlc(daily, "ME")
    price = float(daily["close"].iloc[-1])
    corr = rolling_corr_with_btc(daily["close"], list(btc["close"].values), window=90) \
        if sym != "BTCUSDT" else float("nan")
    btc_trend = get_btc_trend(ex); dom = btc_dominance_proxy(ex)

    # (A) CŨ — báo cáo đầu tư v8 (heuristic)
    rep = build_investment_report(sym, price, daily, dfW, dfM, btc, eth, btc_trend, dom, corr)
    p_old = _heuristic_pup(rep.forecast_dist.get("dir_score", 0.0))

    # (B) KIỂM CHỨNG + HIỆU CHỈNH trên chính lịch sử coin này
    dq = data_quality_score(daily, dfW, dfM, btc, eth)
    ds = build_walkforward_dataset(daily, btc, eth, horizon=horizon, step=step)
    res = walkforward_validate(ds)
    weights = fit_adaptive_weights(ds)
    model = fit_forecast_model(ds)

    # (C) MỚI — xác suất đã hiệu chỉnh tại nến cuối
    cur = _features_current(daily, btc, eth)
    if model is not None and cur is not None and "error" not in res:
        p_new = predict_up(model, cur); calibrated = True
    else:
        p_new = p_old; calibrated = False

    return {"report": rep, "dq": dq, "res": res, "weights": weights, "model": model,
            "p_old": p_old, "p_new": p_new, "calibrated": calibrated,
            "horizon": horizon, "sym": sym, "price": price}


def render_calibration_compare(out: Dict) -> str:
    r = out["report"]; res = out["res"]; dq = out["dq"]; H = out["horizon"]
    fd = r.forecast_dist
    L = ["\n" + "#" * 78,
         f"#   SO SÁNH TRƯỚC vs SAU HIỆU CHỈNH HỆ SỐ — {out['sym']} (horizon {H} ngày)",
         "#" * 78]
    L.append(f"\n[TRƯỚC — heuristic, chưa hiệu chỉnh]")
    L.append(f"   P(giá TĂNG trong {H} ngày) = {out['p_old']*100:.0f}%")
    L.append(f"   (thiên hướng 12 tháng: Bull {fd['bull']*100:.0f}% / Sideway {fd['sideway']*100:.0f}% / Bear {fd['bear']*100:.0f}%)")

    L.append(f"\n[KIỂM CHỨNG — walk-forward trên chính lịch sử {out['sym']}]")
    L.append(f"   Data Quality {dq['score']}/100 ({dq['note']})")
    if "error" in res:
        L.append(f"   {res['error']}")
    else:
        L.append(f"   Out-of-sample: model đúng hướng {res['model_dir_hit']*100:.1f}% "
                 f"vs baseline {res['majority_hit']*100:.1f}% → EDGE {res['edge']*100:+.1f}% "
                 f"({'CÓ edge quá khứ' if res['edge']>0.03 else 'CHƯA rõ edge — dùng thận trọng'})")
        if out["weights"]:
            ranked = sorted(out["weights"].items(), key=lambda kv: abs(kv[1]["lift_pct"]), reverse=True)[:5]
            L.append("   Hệ số điều chỉnh theo lift đo được: " +
                     ", ".join(f"{f}({w['lift_pct']:+.0f}%)" for f, w in ranked))

    L.append(f"\n[SAU — đã hiệu chỉnh hệ số từ lịch sử]")
    if out["calibrated"]:
        delta = (out["p_new"] - out["p_old"]) * 100
        L.append(f"   P(giá TĂNG trong {H} ngày) = {out['p_new']*100:.0f}%   (Δ so với heuristic: {delta:+.0f} điểm %)")
        edge = res.get("edge", 0)
        if edge > 0.03:
            L.append("   → Nên tin kết quả MỚI hơn: model calibrated có edge đo được trên quá khứ.")
        else:
            L.append("   → EDGE quá khứ chưa rõ → xem MỚI như tham khảo, chưa nên thay hẳn heuristic.")
    else:
        L.append("   Chưa đủ dữ liệu / thiếu scikit-learn để hiệu chỉnh → giữ nguyên heuristic.")
    L.append("\nLưu ý: walk-forward đo edge QUÁ KHỨ (đã trừ nhìn trộm), KHÔNG đảm bảo tương lai. "
             "Không phải lời khuyên đầu tư.")
    return "\n".join(L)


def calibration_main():
    print("\n=== PHÂN TÍCH + TỰ HIỆU CHỈNH (v9) — CŨ vs MỚI ===")
    if not SK_OK:
        print("⚠ Cần scikit-learn để hiệu chỉnh: pip install scikit-learn (vẫn xem được kết quả heuristic).")
    print("Select Exchange: 1) Binance 2) MEXC 3) Bybit")
    ex_raw = input("Choice [1]: ").strip() or "1"
    exchange = {"1": "binance", "2": "mexc", "3": "bybit"}.get(ex_raw, normalize_exchange(ex_raw))
    print("Menu: 1) BTCUSDT 2) ETHUSDT 3) SOLUSDT 4) BNBUSDT 5) XRPUSDT")
    menu = {"1": "BTCUSDT", "2": "ETHUSDT", "3": "SOLUSDT", "4": "BNBUSDT", "5": "XRPUSDT"}
    raw = input("Nhập tối đa 3 coin: ").strip()
    syms = [menu.get(c.strip(), normalize_symbol(c.strip())) for c in raw.split(",")[:3] if c.strip()] or ["BTCUSDT"]
    h = input("Horizon dự báo (ngày) [45]: ").strip()
    horizon = int(h) if h.isdigit() else 45
    for sym in syms:
        try:
            print(f"\n>>> {sym}: đang phân tích + kiểm chứng + hiệu chỉnh (có thể mất chút thời gian)...")
            out = analyze_with_calibration(sym, exchange, horizon=horizon)
            print(render_investment_text(out["report"]))
            print(render_calibration_compare(out))
        except Exception as e:
            print(f"  Lỗi {sym}: {e}")


def main():
    print("=" * 64)
    print("  CRYPTO PLANNER v9 — Execution + Investment + Self-calibration")
    print("=" * 64)
    print("Chọn chế độ:")
    print("  1) Execution planner   — 2-way setup 4H/1H/15m (engine thực thi)")
    print("  2) Investment analysis — Cycle/Grade/Forecast/Portfolio (heuristic)")
    print("  3) Phân tích + TỰ HIỆU CHỈNH — chạy walk-forward, so CŨ vs MỚI (điều chỉnh hệ số)")
    mode = input("Mode [default 3]: ").strip() or "3"
    if mode == "1":
        execution_main()
    elif mode == "2":
        investment_main()
    else:
        calibration_main()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã dừng. Bye!")
        sys.exit(0)
