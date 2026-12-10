import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ============================================================
# AI TRADING ANALYST — MULTI-ENGINE EDITION
# Gemini model is intentionally fixed to Gemini 3.5 Flash-Lite.
# Analysis only: no exchange credentials, orders, or auto-trading.
# ============================================================

st.set_page_config(
    page_title="AI Trading Analyst",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEMINI_MODEL = "gemini-3.5-flash-lite"
BINANCE_SPOT = "https://api.binance.com"
BINANCE_FUTURES = "https://fapi.binance.com"
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"

TIMEFRAMES = {
    "5m": {"binance": "5m", "twelve": "5min"},
    "15m": {"binance": "15m", "twelve": "15min"},
    "1h": {"binance": "1h", "twelve": "1h"},
    "4h": {"binance": "4h", "twelve": "4h"},
    "1D": {"binance": "1d", "twelve": "1day"},
}


def get_secret(name, default=None):
    """Read Streamlit secrets, then environment variables."""
    try:
        value = st.secrets.get(name, default)
        if value not in (None, ""):
            return value
    except Exception:
        pass
    return os.getenv(name, default)


def api_get(url, params=None, timeout=20):
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict):
        if payload.get("status") == "error":
            raise RuntimeError(payload.get("message", "Data provider error"))
        if payload.get("code") not in (None, 0):
            raise RuntimeError(payload.get("msg", "Exchange API error"))
    return payload


@st.cache_data(ttl=30, show_spinner=False)
def fetch_binance_ohlc(symbol, interval, limit=300):
    raw = api_get(
        f"{BINANCE_SPOT}/api/v3/klines",
        {"symbol": symbol, "interval": interval, "limit": limit},
    )
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("Binance returned no candle data.")
    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=columns)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_gold_ohlc(interval, api_key, limit=300):
    if not api_key:
        raise RuntimeError(
            "Gold data needs TWELVE_DATA_API_KEY in Streamlit Secrets. "
            "BTC and ETH can use Binance public market data without a key."
        )
    payload = api_get(
        TWELVE_DATA_URL,
        {
            "symbol": "XAU/USD",
            "interval": interval,
            "outputsize": limit,
            "apikey": api_key,
            "timezone": "UTC",
        },
    )
    values = payload.get("values", [])
    if not values:
        raise RuntimeError(payload.get("message", "Twelve Data returned no gold candles."))
    df = pd.DataFrame(values)
    df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df:
        df["volume"] = np.nan
    return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna(
        subset=["timestamp", "open", "high", "low", "close"]
    ).sort_values("timestamp").reset_index(drop=True)


@st.cache_data(ttl=30, show_spinner=False)
def fetch_binance_flow(symbol):
    """Latest funding rate and current open interest; no fabricated OI change."""
    funding = api_get(
        f"{BINANCE_FUTURES}/fapi/v1/fundingRate",
        {"symbol": symbol, "limit": 1},
    )
    oi = api_get(
        f"{BINANCE_FUTURES}/fapi/v1/openInterest",
        {"symbol": symbol},
    )
    latest_funding = float(funding[-1]["fundingRate"]) if funding else None
    current_oi = float(oi["openInterest"]) if isinstance(oi, dict) and "openInterest" in oi else None
    funding_time = None
    if funding:
        funding_time = pd.to_datetime(funding[-1]["fundingTime"], unit="ms", utc=True).isoformat()
    return {
        "funding_rate": latest_funding,
        "open_interest": current_oi,
        "funding_timestamp": funding_time,
        "source": "Binance USD-M Futures public endpoints",
    }


def load_csv(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    if "timestamp" not in df:
        df["timestamp"] = range(len(df))
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df:
        df["volume"] = np.nan
    else:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df.dropna(subset=required).reset_index(drop=True)
    if len(df) < 60:
        raise ValueError("Please provide at least 60 valid candles for indicator analysis.")
    return df


def rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyse_technical(raw_df):
    df = raw_df.copy().reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(df) < 60:
        raise ValueError("At least 60 candles are needed for a stable indicator snapshot.")

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["rsi14"] = rsi_series(df["close"])
    fast = df["close"].ewm(span=12, adjust=False).mean()
    slow = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = fast - slow
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = true_range.rolling(14).mean()

    # Five-candle fractal swing references. The latest two are descriptive,
    # not proof of institutional order flow.
    df["swing_high"] = False
    df["swing_low"] = False
    for i in range(2, len(df) - 2):
        df.loc[i, "swing_high"] = df["high"].iloc[i] == df["high"].iloc[i - 2:i + 3].max()
        df.loc[i, "swing_low"] = df["low"].iloc[i] == df["low"].iloc[i - 2:i + 3].min()

    swing_highs = df[df["swing_high"]]
    swing_lows = df[df["swing_low"]]
    last = df.iloc[-1]

    structure = "Not enough confirmed swings"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        higher_high = swing_highs["high"].iloc[-1] > swing_highs["high"].iloc[-2]
        higher_low = swing_lows["low"].iloc[-1] > swing_lows["low"].iloc[-2]
        lower_high = swing_highs["high"].iloc[-1] < swing_highs["high"].iloc[-2]
        lower_low = swing_lows["low"].iloc[-1] < swing_lows["low"].iloc[-2]
        if higher_high and higher_low:
            structure = "Higher highs and higher lows"
        elif lower_high and lower_low:
            structure = "Lower highs and lower lows"
        else:
            structure = "Mixed / range-like swing structure"

    last_swing_high = float(swing_highs["high"].iloc[-1]) if len(swing_highs) else None
    last_swing_low = float(swing_lows["low"].iloc[-1]) if len(swing_lows) else None

    break_event = "No clear close beyond latest confirmed swing"
    if last_swing_high is not None and float(last["close"]) > last_swing_high:
        break_event = "Possible bullish break above latest confirmed swing high"
    elif last_swing_low is not None and float(last["close"]) < last_swing_low:
        break_event = "Possible bearish break below latest confirmed swing low"

    fvgs = []
    for i in range(max(2, len(df) - 40), len(df)):
        if float(df["low"].iloc[i]) > float(df["high"].iloc[i - 2]):
            fvgs.append({
                "type": "Bullish three-candle gap candidate",
                "lower": float(df["high"].iloc[i - 2]),
                "upper": float(df["low"].iloc[i]),
                "candle_index": i,
            })
        if float(df["high"].iloc[i]) < float(df["low"].iloc[i - 2]):
            fvgs.append({
                "type": "Bearish three-candle gap candidate",
                "lower": float(df["high"].iloc[i]),
                "upper": float(df["low"].iloc[i - 2]),
                "candle_index": i,
            })

    score = 0
    reasons = []
    if last["ema20"] > last["ema50"]:
        score += 1
        reasons.append("EMA20 is above EMA50")
    elif last["ema20"] < last["ema50"]:
        score -= 1
        reasons.append("EMA20 is below EMA50")

    if pd.notna(last["rsi14"]):
        if last["rsi14"] >= 55:
            score += 1
            reasons.append("RSI is above 55")
        elif last["rsi14"] <= 45:
            score -= 1
            reasons.append("RSI is below 45")

    if last["macd_hist"] > 0:
        score += 1
        reasons.append("MACD histogram is positive")
    elif last["macd_hist"] < 0:
        score -= 1
        reasons.append("MACD histogram is negative")

    if structure == "Higher highs and higher lows":
        score += 1
        reasons.append("Swing structure is making higher highs and higher lows")
    elif structure == "Lower highs and lower lows":
        score -= 1
        reasons.append("Swing structure is making lower highs and lower lows")

    if score >= 2:
        technical_bias = "Bullish"
    elif score <= -2:
        technical_bias = "Bearish"
    else:
        technical_bias = "Mixed / neutral"

    volume_ratio = None
    if "volume" in df and df["volume"].notna().sum() >= 25:
        avg_volume = df["volume"].rolling(20).mean().iloc[-1]
        if pd.notna(avg_volume) and avg_volume > 0:
            volume_ratio = float(df["volume"].iloc[-1] / avg_volume)

    summary = {
        "latest_close": float(last["close"]),
        "ema20": float(last["ema20"]),
        "ema50": float(last["ema50"]),
        "rsi14": float(last["rsi14"]) if pd.notna(last["rsi14"]) else None,
        "macd_histogram": float(last["macd_hist"]),
        "atr14": float(last["atr14"]) if pd.notna(last["atr14"]) else None,
        "structure": structure,
        "break_event": break_event,
        "latest_swing_high": last_swing_high,
        "latest_swing_low": last_swing_low,
        "fvg_candidates": fvgs[-6:],
        "technical_bias": technical_bias,
        "technical_score": score,
        "technical_reasons": reasons,
        "volume_vs_20_candle_average": volume_ratio,
        "candles_analysed": len(df),
    }
    return df, summary


def make_candlestick_chart(df, title):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["timestamp"] if "timestamp" in df else df.index,
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="Price",
    ))
    if "ema20" in df:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema20"], name="EMA 20", line={"width": 1.4}))
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema50"], name="EMA 50", line={"width": 1.4}))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=480,
        xaxis_rangeslider_visible=False,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        legend={"orientation": "h"},
    )
    return fig


def call_gemini(prompt, image_uploads=None):
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it under Streamlit → Manage app → Settings → Secrets."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    contents = [prompt]
    for upload in image_uploads or []:
        contents.append(
            types.Part.from_bytes(
                data=upload.getvalue(),
                mime_type=upload.type or "image/png",
            )
        )

    # Temporary 503/429 responses are retried. No model substitution is made:
    # the app always requests the Gemini 3.5 Flash-Lite model specified above.
    last_error = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
            )
            text = getattr(response, "text", None)
            if not text:
                raise RuntimeError("Gemini returned an empty response.")
            return text
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            retryable = any(token in message for token in ["503", "429", "unavailable", "resource_exhausted", "temporarily"])
            if not retryable or attempt == 2:
                break
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"{GEMINI_MODEL} request failed after retries: {last_error}")


def direction_score(direction):
    return {"Bullish": 1, "Neutral": 0, "Bearish": -1, "Not assessed": None}.get(direction)


# ============================================================
# HEADER + SIDEBAR
# ============================================================

st.title("📈 AI Trading Analyst")
st.caption("Multi-engine market intelligence · BTCUSDT / ETHUSDT / XAUUSD")

with st.sidebar:
    st.header("Market workspace")
    market = st.selectbox("Market", ["BTCUSDT", "ETHUSDT", "XAUUSD"])
    timeframe = st.selectbox("Primary timeframe", list(TIMEFRAMES.keys()), index=2)
    st.caption("Data refreshes when you reload the app or change the inputs.")
    st.divider()

    st.subheader("Risk framework")
    balance = st.number_input("Account balance (INR)", min_value=0.0, value=50000.0, step=1000.0)
    risk_pct = st.number_input("Risk per trade (%)", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
    leverage = st.number_input("Leverage (reference only)", min_value=1.0, max_value=100.0, value=10.0)
    st.metric("Planned cash risk", f"₹{balance * risk_pct / 100:,.2f}")
    st.caption("Position size still requires a verified entry, stop and contract specification.")

    st.divider()
    st.subheader("Data options")
    use_csv = st.checkbox("Use my own OHLC CSV instead of automatic candles", value=False)

st.info(
    "Analysis and education only. The app does not place orders. "
    "A model verdict is not a probability of profit or a guaranteed signal."
)

# ============================================================
# FOUR-ENGINE INPUTS
# ============================================================

st.subheader("Four-engine analysis")

engine_tabs = st.tabs(["① Technical", "② Flow", "③ Narrative", "④ Macro"])

with engine_tabs[0]:
    st.write("Technical evidence is calculated from candle data: EMA, RSI, MACD, ATR, swing structure and three-candle gap candidates.")
    st.caption("BOS/CHoCH and FVG labels are mechanical approximations, not verified institutional order flow.")

with engine_tabs[1]:
    st.write("For BTC and ETH, the app retrieves the latest Binance USD-M funding rate and current open interest when the public endpoints are available.")
    st.caption("The current open-interest endpoint does not provide an open-interest change series. The app will not invent one. Gold derivatives data is not connected.")

with engine_tabs[2]:
    news_text = st.text_area(
        "Paste recent headlines or market context (optional)",
        placeholder="Paste headlines, event summaries or your own observations here. Include source and timestamp if available.",
        height=120,
    )
    narrative_direction = st.selectbox(
        "Your initial narrative read",
        ["Not assessed", "Bullish", "Neutral", "Bearish"],
        index=0,
    )

with engine_tabs[3]:
    macro_direction = st.selectbox(
        "Your macro backdrop assessment",
        ["Not assessed", "Bullish", "Neutral", "Bearish"],
        index=0,
    )
    macro_notes = st.text_area(
        "Macro notes (optional)",
        placeholder="For example: DXY direction, US yields, central-bank decisions, CPI/NFP, risk sentiment. Add dates and sources where possible.",
        height=120,
    )

# ============================================================
# MARKET DATA
# ============================================================

st.divider()
st.subheader("Market data")

csv_file = None
if use_csv:
    csv_file = st.file_uploader(
        "Upload OHLC CSV",
        type=["csv"],
        key="market_ohlc_csv",
        help="Required columns: open, high, low, close. Timestamp and volume are optional.",
    )

market_df = None
technical = None
flow = None
data_error = None
data_source = None

with st.spinner("Loading market candles..."):
    try:
        if use_csv and csv_file is not None:
            market_df = load_csv(csv_file)
            data_source = "User-uploaded OHLC CSV"
        elif use_csv and csv_file is None:
            st.info("Upload a CSV to run technical analysis, or turn off the CSV option to use automatic market data.")
        elif market in ["BTCUSDT", "ETHUSDT"]:
            market_df = fetch_binance_ohlc(
                market,
                TIMEFRAMES[timeframe]["binance"],
                300,
            )
            data_source = "Binance spot public candles"
        else:
            market_df = fetch_gold_ohlc(
                TIMEFRAMES[timeframe]["twelve"],
                get_secret("TWELVE_DATA_API_KEY"),
                300,
            )
            data_source = "Twelve Data XAU/USD candles"

        if market_df is not None:
            market_df, technical = analyse_technical(market_df)
    except Exception as exc:
        data_error = str(exc)

if data_error:
    st.error(f"Market data unavailable: {data_error}")

if market_df is not None and technical is not None:
    st.caption(f"Data source: {data_source} · Last candle: {market_df['timestamp'].iloc[-1] if 'timestamp' in market_df else 'CSV index'}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest close", f"{technical['latest_close']:,.4f}")
    c2.metric("Technical bias", technical["technical_bias"])
    c3.metric("RSI (14)", f"{technical['rsi14']:.1f}" if technical["rsi14"] is not None else "N/A")
    c4.metric("ATR (14)", f"{technical['atr14']:.4f}" if technical["atr14"] is not None else "N/A")

    st.plotly_chart(make_candlestick_chart(market_df, f"{market} · {timeframe}"), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Structure and levels")
        st.write("Swing structure:", technical["structure"])
        st.write("Break check:", technical["break_event"])
        st.write("Latest confirmed swing high:", technical["latest_swing_high"])
        st.write("Latest confirmed swing low:", technical["latest_swing_low"])
    with right:
        st.markdown("#### Indicator evidence")
        st.write("EMA20:", f"{technical['ema20']:,.4f}")
        st.write("EMA50:", f"{technical['ema50']:,.4f}")
        st.write("MACD histogram:", f"{technical['macd_histogram']:.6f}")
        st.write("Volume vs 20-candle average:", f"{technical['volume_vs_20_candle_average']:.2f}x" if technical["volume_vs_20_candle_average"] is not None else "Unavailable")

    st.markdown("#### Recent FVG candidates")
    if technical["fvg_candidates"]:
        st.dataframe(pd.DataFrame(technical["fvg_candidates"]), use_container_width=True, hide_index=True)
    else:
        st.write("No recent three-candle gap candidate detected.")

    st.download_button(
        "Download candle data with indicators",
        market_df.to_csv(index=False),
        file_name=f"{market}_{timeframe}_analysis.csv",
        mime="text/csv",
    )

# ============================================================
# FLOW ENGINE
# ============================================================

st.divider()
st.subheader("② Flow engine")

if market in ["BTCUSDT", "ETHUSDT"]:
    try:
        with st.spinner("Checking Binance derivatives context..."):
            flow = fetch_binance_flow(market)
        f1, f2, f3 = st.columns(3)
        funding = flow["funding_rate"]
        f1.metric("Latest funding rate", f"{funding * 100:.5f}%" if funding is not None else "Unavailable")
        f2.metric("Current open interest", f"{flow['open_interest']:,.2f}" if flow["open_interest"] is not None else "Unavailable")
        f3.metric("Funding timestamp", flow["funding_timestamp"] or "Unavailable")
        st.caption("Funding is contextual, not a standalone directional signal. Open interest is a snapshot, not a change or a liquidation estimate.")
    except Exception as exc:
        st.warning(f"Flow data unavailable: {exc}")
else:
    st.info("Gold futures positioning is not connected in this version. No crypto derivatives metrics are shown for XAUUSD.")

# ============================================================
# FOUR-SCREENSHOT CHART UPLOAD + GEMINI VISION
# ============================================================

st.divider()
st.subheader("📷 Upload up to 4 chart screenshots")
st.write("Upload multiple timeframes or chart views together. Accepted formats: PNG, JPG and JPEG.")

screenshots = st.file_uploader(
    "Select up to four screenshots",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key="four_chart_screenshots",
    help="You can select up to four images from Photos or Files on your iPad.",
)

if screenshots:
    if len(screenshots) > 4:
        st.error(f"You selected {len(screenshots)} images. Remove {len(screenshots) - 4}; the maximum is four.")
    else:
        st.success(f"{len(screenshots)} / 4 screenshots uploaded.")
        preview_cols = st.columns(2)
        for index, screenshot in enumerate(screenshots):
            if screenshot.size > 12 * 1024 * 1024:
                st.error(f"{screenshot.name} is larger than 12 MB. Please resize it and upload again.")
                continue
            with preview_cols[index % 2]:
                st.image(
                    screenshot,
                    caption=f"Chart {index + 1}: {screenshot.name}",
                    use_container_width=True,
                )

# ============================================================
# AI SYNTHESIS
# ============================================================

st.divider()
st.subheader("🧠 AI market verdict")

technical_json = technical if technical else {"status": "No candle data available"}
flow_json = flow if flow else {"status": "Flow data unavailable or not applicable"}
context_json = {
    "market": market,
    "timeframe": timeframe,
    "narrative_direction_user_assessment": narrative_direction,
    "news_and_narrative_notes_user_supplied": news_text.strip() or "Not supplied",
    "macro_direction_user_assessment": macro_direction,
    "macro_notes_user_supplied": macro_notes.strip() or "Not supplied",
}

st.caption("The AI combines measured technical data, available derivatives data and your supplied narrative/macro context. Missing inputs remain explicitly missing.")

if st.button("⚡ Generate four-engine AI analysis", type="primary", use_container_width=True):
    if not get_secret("GEMINI_API_KEY"):
        st.error("Add GEMINI_API_KEY in Streamlit → Manage app → Settings → Secrets.")
    elif technical is None and not screenshots:
        st.error("Load market candle data or upload at least one chart screenshot first.")
    elif screenshots and len(screenshots) > 4:
        st.error("Please upload no more than four screenshots.")
    else:
        prompt = f"""
You are the synthesis layer of an educational multi-engine trading analysis tool.
The requested model is Gemini 3.5 Flash-Lite. Analyse the supplied evidence conservatively.

MARKET CONTEXT:
{json.dumps(context_json, indent=2, default=str)}

TECHNICAL ENGINE (computed from candles; treat as measured inputs, not perfect truth):
{json.dumps(technical_json, indent=2, default=str)}

FLOW ENGINE (provider data only; do not invent missing fields):
{json.dumps(flow_json, indent=2, default=str)}

USER-SUPPLIED NEWS/NARRATIVE AND MACRO NOTES:
Narrative: {news_text.strip() or "Not supplied"}
Macro: {macro_notes.strip() or "Not supplied"}

If chart screenshots are attached, analyse each separately, identify the timeframe only if visibly readable,
and then compare them for confluence. Do not invent unreadable prices, hidden indicators, order flow,
liquidation levels, news, funding, open interest changes, or macro releases. Distinguish observed facts,
computed metrics, user-supplied claims, and hypotheses.

Return these sections:
1. EXECUTIVE VERDICT: LONG BIAS / SHORT BIAS / WAIT. Explain why. If evidence conflicts or is incomplete,
   choose WAIT.
2. FOUR-ENGINE SCORECARD: Technical, Flow, Narrative, Macro. For each, state bullish/bearish/neutral/
   unavailable, evidence, and limitations. Never score missing data as neutral evidence.
3. MULTI-TIMEFRAME / SCREENSHOT CONFLUENCE: explain agreement and disagreement between the images,
   only where visible.
4. MARKET STRUCTURE: swing structure, possible BOS/CHoCH, liquidity reference areas and FVG candidates.
   Label approximations and do not claim institutional confirmation.
5. CONDITIONAL SCENARIOS: bullish scenario, bearish scenario, confirmation needed, invalidation.
6. TRADE PLANNING FRAMEWORK: only propose an entry zone, stop reference and targets if actual readable
   levels and sufficient data support them. Otherwise say the levels cannot responsibly be specified.
   Include risk/reward only when calculable. No guaranteed returns.
7. WHAT WOULD CHANGE THE VERDICT: list concrete observable conditions.
8. DATA QUALITY: list missing, stale, unclear or user-supplied-only inputs.

Do not claim access to live data beyond the exact provider data supplied. Do not present this as financial
advice or an instruction to place a trade. Confidence is a qualitative evidence-strength label, not a
statistical probability unless a validated backtest is provided.
"""
        try:
            with st.spinner(f"Gemini {GEMINI_MODEL} is analysing the available evidence..."):
                result = call_gemini(prompt, screenshots if screenshots else None)
            st.markdown(result)
            st.download_button(
                "Download AI analysis",
                result,
                file_name=f"{market}_{timeframe}_AI_analysis.txt",
                mime="text/plain",
            )
        except Exception as exc:
            st.error(str(exc))

# ============================================================
# LIMITATIONS / FOOTER
# ============================================================

st.divider()
with st.expander("Data sources, limitations and safety"):
    st.markdown(
        f"""
- **AI model:** `{GEMINI_MODEL}` (fixed; no automatic downgrade to an older model).
- **BTC/ETH candles:** Binance public spot market data.
- **BTC/ETH derivatives context:** Binance USD-M public funding and current open-interest endpoints.
- **Gold candles:** Twelve Data XAU/USD; requires `TWELVE_DATA_API_KEY`.
- **Narrative and macro:** User-supplied notes in this version; not independently verified.
- **Screenshots:** Up to four PNG/JPG/JPEG images per analysis request.
- No exchange account connection, order placement, automated execution, verified order book, liquidation heatmap,
  or independently validated strategy backtest is included.
- Technical labels such as swing structure, break checks and FVGs are mechanical approximations.
- The AI may make mistakes. Verify all levels and data independently before making decisions.
        """
    )

st.caption("AI Trading Analyst · Multi-engine research workspace · Analysis only · No trade execution")
