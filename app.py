import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ============================================================
# AI TRADING ANALYST V2 — multi-engine, analysis-only workspace
# ============================================================

st.set_page_config(
    page_title="AI Trading Analyst V2",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BINANCE_SPOT = "https://api.binance.com"
BINANCE_FUTURES = "https://fapi.binance.com"
TWELVE_DATA = "https://api.twelvedata.com/time_series"

TIMEFRAMES = {
    "5m": {"binance": "5m", "twelve": "5min"},
    "15m": {"binance": "15m", "twelve": "15min"},
    "1h": {"binance": "1h", "twelve": "1h"},
    "4h": {"binance": "4h", "twelve": "4h"},
    "1D": {"binance": "1d", "twelve": "1day"},
}


def get_secret(name, default=None):
    """Read Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, default)
        if value not in (None, ""):
            return value
    except Exception:
        pass
    return os.getenv(name, default)


def api_get(url, params=None, timeout=15):
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        raise RuntimeError(payload.get("message", "Data provider returned an error"))
    if isinstance(payload, dict) and payload.get("code") not in (None, 0):
        raise RuntimeError(payload.get("msg", "Exchange API error"))
    return payload


def fetch_binance_ohlc(symbol, interval, limit=300):
    raw = api_get(
        f"{BINANCE_SPOT}/api/v3/klines",
        {"symbol": symbol, "interval": interval, "limit": limit},
    )
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("No candle data was returned by Binance.")
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)


def fetch_gold_ohlc(interval):
    key = get_secret("TWELVE_DATA_API_KEY")
    if not key:
        raise RuntimeError(
            "Gold feed needs TWELVE_DATA_API_KEY in Streamlit Secrets. "
            "Alternatively upload an OHLC CSV for XAUUSD."
        )
    payload = api_get(
        TWELVE_DATA,
        {
            "symbol": "XAU/USD",
            "interval": interval,
            "outputsize": 300,
            "apikey": key,
            "timezone": "UTC",
        },
    )
    values = payload.get("values") if isinstance(payload, dict) else None
    if not values:
        message = payload.get("message", "No XAU/USD candle data returned") if isinstance(payload, dict) else "Invalid gold response"
        raise RuntimeError(message)
    df = pd.DataFrame(values)
    df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df:
            df[col] = np.nan if col == "volume" else None
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_market_data(market, timeframe):
    interval = TIMEFRAMES[timeframe]
    if market == "XAUUSD":
        return fetch_gold_ohlc(interval["twelve"]), "Twelve Data · XAU/USD"
    symbol = "BTCUSDT" if market == "BTCUSDT" else "ETHUSDT"
    return fetch_binance_ohlc(symbol, interval["binance"]), "Binance Spot · public klines"


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def add_indicators(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    d["rsi14"] = rsi(d["close"])
    prev_close = d["close"].shift(1)
    tr = pd.concat(
        [d["high"] - d["low"], (d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["volume_sma20"] = d["volume"].rolling(20).mean()
    return d


def technical_engine(df):
    d = add_indicators(df)
    if len(d) < 30:
        raise ValueError("At least 30 candles are needed for the technical engine.")

    # Confirmed pivot approximation: two candles on each side.
    d["swing_high"] = False
    d["swing_low"] = False
    for i in range(2, len(d) - 2):
        d.loc[i, "swing_high"] = d.loc[i, "high"] == d.loc[i - 2:i + 2, "high"].max()
        d.loc[i, "swing_low"] = d.loc[i, "low"] == d.loc[i - 2:i + 2, "low"].min()

    highs = d.loc[d["swing_high"], "high"]
    lows = d.loc[d["swing_low"], "low"]
    last = d.iloc[-1]
    previous = d.iloc[-2]
    score = 0
    evidence = []

    if last["close"] > last["ema20"] > last["ema50"]:
        score += 1
        evidence.append("Price is above EMA20 and EMA50 (bullish alignment).")
    elif last["close"] < last["ema20"] < last["ema50"]:
        score -= 1
        evidence.append("Price is below EMA20 and EMA50 (bearish alignment).")
    else:
        evidence.append("EMA20/EMA50 alignment is mixed.")

    if last["rsi14"] >= 55:
        score += 1
        evidence.append(f"RSI(14) is {last['rsi14']:.1f}, showing positive momentum.")
    elif last["rsi14"] <= 45:
        score -= 1
        evidence.append(f"RSI(14) is {last['rsi14']:.1f}, showing negative momentum.")
    else:
        evidence.append(f"RSI(14) is {last['rsi14']:.1f}, in a middle zone.")

    structure = "Range / unclear"
    if len(highs) >= 2 and len(lows) >= 2:
        hh = highs.iloc[-1] > highs.iloc[-2]
        hl = lows.iloc[-1] > lows.iloc[-2]
        lh = highs.iloc[-1] < highs.iloc[-2]
        ll = lows.iloc[-1] < lows.iloc[-2]
        if hh and hl:
            structure = "Higher highs + higher lows"
            score += 1
        elif lh and ll:
            structure = "Lower highs + lower lows"
            score -= 1
        evidence.append(f"Recent swing structure: {structure}.")
    else:
        evidence.append("Not enough confirmed swing points to classify structure.")

    # Simple three-candle FVG candidates, not institutional order-flow proof.
    gaps = []
    start = max(2, len(d) - 80)
    for i in range(start, len(d)):
        if d.iloc[i]["low"] > d.iloc[i - 2]["high"]:
            gaps.append({"type": "Bullish FVG candidate", "low": float(d.iloc[i - 2]["high"]), "high": float(d.iloc[i]["low"]), "time": d.iloc[i]["timestamp"]})
        if d.iloc[i]["high"] < d.iloc[i - 2]["low"]:
            gaps.append({"type": "Bearish FVG candidate", "low": float(d.iloc[i]["high"]), "high": float(d.iloc[i - 2]["low"]), "time": d.iloc[i]["timestamp"]})

    # Recent pivot levels are only proxies for potential liquidity pools.
    recent_high = float(highs.iloc[-1]) if len(highs) else float(d["high"].tail(20).max())
    recent_low = float(lows.iloc[-1]) if len(lows) else float(d["low"].tail(20).min())

    # Mechanical BOS-style close beyond most recent confirmed pivot.
    bos = "No recent close-based break detected"
    if len(highs) and last["close"] > recent_high and previous["close"] <= recent_high:
        bos = "Bullish close above latest confirmed swing high (BOS candidate)"
        score += 1
    elif len(lows) and last["close"] < recent_low and previous["close"] >= recent_low:
        bos = "Bearish close below latest confirmed swing low (BOS candidate)"
        score -= 1

    if score >= 2:
        bias = "Bullish"
    elif score <= -2:
        bias = "Bearish"
    else:
        bias = "Neutral / mixed"

    atr = float(last["atr14"]) if pd.notna(last["atr14"]) else float((d["high"] - d["low"]).tail(14).mean())
    price = float(last["close"])
    return {
        "data": d,
        "score": score,
        "bias": bias,
        "evidence": evidence,
        "structure": structure,
        "bos": bos,
        "rsi": float(last["rsi14"]),
        "atr": atr,
        "price": price,
        "swing_high": recent_high,
        "swing_low": recent_low,
        "gaps": gaps[-8:],
    }


def fetch_binance_flow(symbol):
    """Public derivatives snapshots. Not available for XAUUSD."""
    funding = api_get(f"{BINANCE_FUTURES}/fapi/v1/premiumIndex", {"symbol": symbol})
    oi = api_get(f"{BINANCE_FUTURES}/fapi/v1/openInterest", {"symbol": symbol})
    ticker = api_get(f"{BINANCE_FUTURES}/fapi/v1/ticker/24hr", {"symbol": symbol})
    return {
        "funding_rate": float(funding.get("lastFundingRate", 0.0)),
        "next_funding_time": funding.get("nextFundingTime"),
        "open_interest": float(oi.get("openInterest", 0.0)),
        "quote_volume_24h": float(ticker.get("quoteVolume", 0.0)),
        "price_change_pct_24h": float(ticker.get("priceChangePercent", 0.0)),
    }


def flow_engine(flow):
    rate = flow["funding_rate"]
    score = 0
    notes = []
    if rate > 0.0005:
        score -= 1
        notes.append("Funding is notably positive; crowded-long risk may be elevated.")
    elif rate < -0.0005:
        score += 1
        notes.append("Funding is notably negative; crowded-short risk may be elevated.")
    else:
        notes.append("Funding is near a neutral range.")
    notes.append("Open interest is a current snapshot; direction requires historical OI comparison.")
    notes.append("Liquidation heatmap data is not connected in this version.")
    return score, notes


def combined_verdict(technical_score, flow_score, narrative_bias, macro_bias):
    # The score is a transparent heuristic, not a calibrated probability.
    score = technical_score * 1.0 + flow_score * 0.75
    score += {"Bullish": 0.5, "Bearish": -0.5, "Neutral": 0}.get(narrative_bias, 0)
    score += {"Bullish": 0.5, "Bearish": -0.5, "Neutral": 0}.get(macro_bias, 0)
    if score >= 2:
        return "LONG BIAS", score, "Bullish evidence is stronger; wait for your own entry trigger and defined invalidation."
    if score <= -2:
        return "SHORT BIAS", score, "Bearish evidence is stronger; wait for your own entry trigger and defined invalidation."
    return "WAIT", score, "Evidence is mixed or insufficient. Avoid forcing a trade."


def make_chart(df, market, timeframe):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["timestamp"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=market
    ))
    for col, label in [("ema20", "EMA 20"), ("ema50", "EMA 50"), ("ema200", "EMA 200")]:
        if col in df:
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df[col], mode="lines", name=label))
    fig.update_layout(
        template="plotly_dark", height=540, xaxis_rangeslider_visible=False,
        title=f"{market} · {timeframe}", margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    return fig


# ---------------------------- SIDEBAR ----------------------------
with st.sidebar:
    st.title("📈 AI Analyst V2")
    market = st.selectbox("Market", ["BTCUSDT", "ETHUSDT", "XAUUSD"])
    timeframe = st.selectbox("Primary timeframe", list(TIMEFRAMES.keys()), index=1)
    st.caption("Higher-timeframe context is checked separately when data is available.")
    st.divider()
    st.subheader("Risk controls")
    balance = st.number_input("Account balance (INR)", min_value=0.0, value=50000.0, step=1000.0)
    risk_pct = st.number_input("Risk per trade (%)", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
    leverage = st.number_input("Leverage (reference only)", min_value=1.0, max_value=100.0, value=10.0, step=1.0)
    st.caption("Leverage does not change the amount you should be willing to lose.")
    st.divider()
    st.subheader("Context inputs")
    narrative_bias = st.selectbox("News / sentiment bias", ["Neutral", "Bullish", "Bearish"], index=0)
    macro_bias = st.selectbox("Macro bias", ["Neutral", "Bullish", "Bearish"], index=0)
    st.caption("These are manual inputs until verified news and macro feeds are connected.")
    run = st.button("🔄 Run market analysis", type="primary", use_container_width=True)

# ---------------------------- MAIN HEADER ----------------------------
st.title("AI Trading Intelligence")
st.caption("Four-engine framework · Technical · Derivatives flow · Narrative · Macro")
st.info("Analysis and education only. This app does not execute trades, and its rule-based scores are not probabilities or guaranteed signals.")

if "analysis_bundle" not in st.session_state:
    st.session_state.analysis_bundle = None

if run:
    try:
        with st.spinner("Fetching market candles and analysing evidence..."):
            primary_df, data_source = fetch_market_data(market, timeframe)
            technical = technical_engine(primary_df)
            flow = None
            flow_score = 0
            flow_notes = ["Derivatives flow is not available for this instrument."]
            if market in ("BTCUSDT", "ETHUSDT"):
                try:
                    flow = fetch_binance_flow(market)
                    flow_score, flow_notes = flow_engine(flow)
                except Exception as flow_error:
                    flow_notes = [f"Derivatives feed unavailable: {flow_error}"]
            # Higher-timeframe context: 4h for intraday charts, daily for 4h/1D.
            higher_tf = "4h" if timeframe in ("5m", "15m", "1h") else "1D"
            higher_context = None
            try:
                higher_df, _ = fetch_market_data(market, higher_tf)
                higher_context = technical_engine(higher_df)
            except Exception as higher_error:
                higher_context = {"bias": "Unavailable", "error": str(higher_error)}
            verdict, combined_score, explanation = combined_verdict(
                technical["score"], flow_score, narrative_bias, macro_bias
            )
            st.session_state.analysis_bundle = {
                "market": market,
                "timeframe": timeframe,
                "source": data_source,
                "technical": technical,
                "flow": flow,
                "flow_notes": flow_notes,
                "higher_tf": higher_tf,
                "higher_context": higher_context,
                "narrative_bias": narrative_bias,
                "macro_bias": macro_bias,
                "verdict": verdict,
                "combined_score": combined_score,
                "explanation": explanation,
                "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
    except Exception as exc:
        st.error(f"Market analysis could not run: {exc}")
        st.caption("Check your connection, provider availability and API-key configuration. You can also upload an OHLC CSV below.")

bundle = st.session_state.analysis_bundle
if bundle:
    t = bundle["technical"]
    st.caption(f"Last update: {bundle['updated']} · Data source: {bundle['source']}")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Last price", f"{t['price']:,.4f}")
    v2.metric("Technical bias", t["bias"])
    v3.metric("RSI (14)", f"{t['rsi']:.1f}")
    v4.metric("ATR (14)", f"{t['atr']:,.4f}")

    st.subheader("Combined market verdict")
    verdict_col, score_col = st.columns([2, 1])
    with verdict_col:
        if bundle["verdict"] == "LONG BIAS":
            st.success(f"{bundle['verdict']} — {bundle['explanation']}")
        elif bundle["verdict"] == "SHORT BIAS":
            st.error(f"{bundle['verdict']} — {bundle['explanation']}")
        else:
            st.warning(f"{bundle['verdict']} — {bundle['explanation']}")
    with score_col:
        st.metric("Evidence score", f"{bundle['combined_score']:+.2f}", help="Heuristic score, not a probability or expected return.")

    st.plotly_chart(make_chart(t["data"], bundle["market"], bundle["timeframe"]), use_container_width=True)

    st.subheader("Four analysis engines")
    e1, e2 = st.columns(2)
    with e1:
        with st.container(border=True):
            st.markdown("### 01 · Technical engine")
            st.write(f"**Bias:** {t['bias']}")
            st.write(f"**Structure:** {t['structure']}")
            st.write(f"**Structure break:** {t['bos']}")
            for item in t["evidence"]:
                st.write(f"• {item}")
    with e2:
        with st.container(border=True):
            st.markdown("### 02 · Derivatives flow")
            if bundle["flow"]:
                f = bundle["flow"]
                st.write(f"**Funding rate:** {f['funding_rate'] * 100:.4f}%")
                st.write(f"**Open interest snapshot:** {f['open_interest']:,.2f}")
                st.write(f"**24h futures quote volume:** {f['quote_volume_24h']:,.2f} USDT")
                st.write(f"**24h price change:** {f['price_change_pct_24h']:.2f}%")
            for item in bundle["flow_notes"]:
                st.write(f"• {item}")
    e3, e4 = st.columns(2)
    with e3:
        with st.container(border=True):
            st.markdown("### 03 · Narrative engine")
            st.write(f"**Selected news / sentiment bias:** {bundle['narrative_bias']}")
            st.caption("Manual context only. No live headline feed is connected yet.")
    with e4:
        with st.container(border=True):
            st.markdown("### 04 · Macro engine")
            st.write(f"**Selected macro bias:** {bundle['macro_bias']}")
            st.caption("Manual context only. DXY, yields and economic-calendar feeds are not connected yet.")

    st.subheader("Higher-timeframe confirmation")
    hc = bundle["higher_context"]
    if hc.get("bias") == "Unavailable":
        st.warning(f"{bundle['higher_tf']} context unavailable: {hc.get('error', 'unknown error')}")
    else:
        st.write(f"**{bundle['higher_tf']} technical bias:** {hc['bias']}")
        if hc["bias"] != t["bias"]:
            st.warning("Primary and higher-timeframe bias differ. Treat this as a conflict, not confirmation.")
        else:
            st.success("Primary and higher-timeframe technical biases currently agree.")

    st.subheader("Potential liquidity references and FVG candidates")
    l1, l2 = st.columns(2)
    with l1:
        st.metric("Latest confirmed swing high proxy", f"{t['swing_high']:,.4f}")
        st.metric("Latest confirmed swing low proxy", f"{t['swing_low']:,.4f}")
    with l2:
        if t["gaps"]:
            st.dataframe(pd.DataFrame(t["gaps"]), use_container_width=True, hide_index=True)
        else:
            st.write("No recent three-candle FVG candidates detected.")
    st.caption("Swing levels are potential liquidity references, not verified resting orders. BOS and FVG labels are mechanical approximations.")

    st.subheader("Risk planning")
    risk_cash = balance * risk_pct / 100
    stop_distance = max(t["atr"] * 1.5, t["price"] * 0.0001)
    rcol1, rcol2, rcol3 = st.columns(3)
    rcol1.metric("Planned risk budget", f"₹{risk_cash:,.2f}")
    rcol2.metric("Illustrative stop distance", f"{stop_distance:,.4f}")
    rcol3.metric("Illustrative 2R distance", f"{stop_distance * 2:,.4f}")
    st.caption("Illustrative volatility distances only—not an entry, stop-loss or target recommendation. Instrument contract size, fees, slippage and INR conversion are not modelled.")

    st.download_button(
        "Download analysed candles (CSV)",
        t["data"].to_csv(index=False),
        file_name=f"{bundle['market']}_{bundle['timeframe']}_analysis.csv",
        mime="text/csv",
    )

    # Optional Gemini explanation grounded in computed evidence, not a source of prices.
    gemini_key = get_secret("GEMINI_API_KEY")
    if gemini_key:
        st.divider()
        st.subheader("AI research copilot")
        question = st.text_input("Ask about this analysis", placeholder="Why is the verdict WAIT? What would invalidate the bullish case?")
        if st.button("Ask AI copilot", disabled=not bool(question.strip())):
            try:
                from google import genai
                client = genai.Client(api_key=gemini_key)
                model_name = get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
                evidence = {
                    "market": bundle["market"],
                    "timeframe": bundle["timeframe"],
                    "last_price": t["price"],
                    "technical_bias": t["bias"],
                    "technical_evidence": t["evidence"],
                    "funding_and_flow": bundle["flow"],
                    "narrative_bias_manual": bundle["narrative_bias"],
                    "macro_bias_manual": bundle["macro_bias"],
                    "combined_verdict": bundle["verdict"],
                    "score": bundle["combined_score"],
                }
                prompt = (
                    "You are an educational market research assistant. Explain only the supplied evidence. "
                    "Do not invent live prices, news, order flow, liquidation levels or probabilities. "
                    "Clearly distinguish observed data from hypotheses, mention missing feeds, and never guarantee a trade.\n\n"
                    f"Evidence: {evidence}\n\nUser question: {question}"
                )
                answer = None
                for attempt in range(2):
                    try:
                        response = client.models.generate_content(model=model_name, contents=prompt)
                        answer = response.text
                        break
                    except Exception as api_error:
                        message = str(api_error)
                        if attempt == 0 and ("503" in message or "UNAVAILABLE" in message or "429" in message):
                            time.sleep(2)
                            continue
                        raise
                st.markdown(answer or "The AI model returned no text.")
            except Exception as ai_error:
                st.error(f"AI copilot unavailable: {ai_error}")
                st.caption("The market-data and rule-based analysis above can still work without Gemini.")
    else:
        st.info("Add GEMINI_API_KEY to Streamlit Secrets to enable the optional AI research copilot.")
else:
    st.markdown("### Your analysis workspace is ready")
    st.write("Choose a market and timeframe in the sidebar, then press **Run market analysis**.")
    st.write("BTCUSDT and ETHUSDT use public Binance spot candles. XAUUSD requires a Twelve Data API key or an uploaded CSV.")

# ---------------------------- CSV FALLBACK ----------------------------
st.divider()
st.subheader("Manual OHLC CSV fallback")
st.caption("Upload a CSV with timestamp, open, high, low, close and optional volume. This is useful when a provider feed is unavailable.")
upload = st.file_uploader("Upload OHLC CSV", type=["csv"], key="manual_csv")
if upload is not None:
    try:
        csv_df = pd.read_csv(upload)
        csv_df.columns = [c.strip().lower() for c in csv_df.columns]
        required = ["open", "high", "low", "close"]
        missing = [c for c in required if c not in csv_df.columns]
        if missing:
            raise ValueError("Missing columns: " + ", ".join(missing))
        if "timestamp" not in csv_df.columns:
            csv_df["timestamp"] = range(len(csv_df))
        csv_df["timestamp"] = pd.to_datetime(csv_df["timestamp"], errors="coerce", utc=True)
        for c in required + (["volume"] if "volume" in csv_df.columns else []):
            csv_df[c] = pd.to_numeric(csv_df[c], errors="coerce")
        if "volume" not in csv_df.columns:
            csv_df["volume"] = 0.0
        csv_df = csv_df.dropna(subset=required).reset_index(drop=True)
        if len(csv_df) < 30:
            raise ValueError("Upload at least 30 valid candles.")
        csv_tech = technical_engine(csv_df)
        st.success(f"CSV technical bias: {csv_tech['bias']} · Last close: {csv_tech['price']:,.4f}")
        st.plotly_chart(make_chart(csv_tech["data"], "Uploaded CSV", "Custom"), use_container_width=True)
    except Exception as csv_error:
        st.error(f"CSV analysis failed: {csv_error}")

st.divider()
st.caption(
    "V2 status: public BTC/ETH spot candles; Binance derivatives snapshots for BTC/ETH; "
    "Twelve Data XAU/USD integration; rule-based technical engine; manual narrative and macro inputs. "
    "Not yet connected: live news feed, DXY/yields calendar, historical OI trend, liquidation heatmap, "
    "automated backtesting, user accounts, alerts or order execution. Verify all data and trade decisions independently."
)
