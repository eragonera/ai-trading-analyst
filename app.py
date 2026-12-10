import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Trading Analyst",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI Trading Analyst")
st.caption("Manual-analysis workspace · BTCUSD / ETHUSD / XAUUSD")

# --------------------------------------------------
# API KEY MANAGEMENT
# --------------------------------------------------

def get_secret(name, default=None):
    try:
        value = st.secrets.get(name, default)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(name, default)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:
    st.header("Workspace")

    market = st.selectbox(
        "Market",
        ["BTCUSD", "ETHUSD", "XAUUSD"]
    )

    timeframe = st.selectbox(
        "Timeframe",
        ["5m", "15m", "1h"]
    )

    st.divider()

    st.subheader("Risk settings")

    balance = st.number_input(
        "Account balance (INR)",
        min_value=0.0,
        value=50000.0,
        step=1000.0
    )

    risk = st.number_input(
        "Risk per trade (%)",
        min_value=0.1,
        max_value=5.0,
        value=0.5,
        step=0.1
    )

    leverage = st.number_input(
        "Leverage",
        min_value=1.0,
        max_value=100.0,
        value=10.0
    )


# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

st.info(
    "V1 is analysis-only. It does not connect to "
    "an exchange or place orders."
)

uploaded = st.file_uploader(
    "Upload OHLC CSV (timestamp, open, high, low, close; volume optional)",
    type=["csv"]
)

images = st.file_uploader(
    "Upload up to 4 chart screenshots (PNG/JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

# --------------------------------------------------
# CSV PROCESSING
# --------------------------------------------------

def load_csv(file):

    df = pd.read_csv(file)

    df.columns = [
        c.strip().lower() for c in df.columns
    ]

    required = ["open", "high", "low", "close"]

    missing = [
        c for c in required if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    if "timestamp" not in df:
        df["timestamp"] = range(len(df))

    for c in required:
        df[c] = pd.to_numeric(
            df[c], errors="coerce"
        )

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    if len(df) < 10:
        raise ValueError(
            "Upload at least 10 valid candles."
        )

    return df


# --------------------------------------------------
# MARKET STRUCTURE ANALYSIS
# --------------------------------------------------

def analyse(df):

    d = df.copy()

    d["swing_high"] = False
    d["swing_low"] = False

    for i in range(2, len(d) - 2):

        d.loc[i, "swing_high"] = (
            d.high.iloc[i]
            == d.high.iloc[i-2:i+3].max()
        )

        d.loc[i, "swing_low"] = (
            d.low.iloc[i]
            == d.low.iloc[i-2:i+3].min()
        )

    sh = d[d.swing_high]
    sl = d[d.swing_low]

    bias = "Neutral"

    if len(sh) >= 2 and len(sl) >= 2:

        if (
            sh.high.iloc[-1] > sh.high.iloc[-2]
            and sl.low.iloc[-1] > sl.low.iloc[-2]
        ):
            bias = "Bullish structure"

        elif (
            sh.high.iloc[-1] < sh.high.iloc[-2]
            and sl.low.iloc[-1] < sl.low.iloc[-2]
        ):
            bias = "Bearish structure"

    # Fair Value Gap approximations

    gaps = []

    for i in range(max(2, len(d) - 30), len(d)):

        if d.low.iloc[i] > d.high.iloc[i-2]:

            gaps.append((
                "Bullish FVG approximation",
                float(d.high.iloc[i-2]),
                float(d.low.iloc[i])
            ))

        if d.high.iloc[i] < d.low.iloc[i-2]:

            gaps.append((
                "Bearish FVG approximation",
                float(d.high.iloc[i]),
                float(d.low.iloc[i-2])
            ))

    return d, bias, sh, sl, gaps


# --------------------------------------------------
# CSV ANALYSIS DISPLAY
# --------------------------------------------------

if uploaded:

    try:

        df = load_csv(uploaded)

        d, bias, sh, sl, gaps = analyse(df)

        a, b, c = st.columns(3)

        a.metric(
            "Latest close",
            f"{df.close.iloc[-1]:,.4f}"
        )

        b.metric(
            "Market structure",
            bias
        )

        c.metric(
            "Candles",
            len(df)
        )

        fig = go.Figure([
            go.Candlestick(
                x=df.timestamp,
                open=df.open,
                high=df.high,
                low=df.low,
                close=df.close
            )
        ])

        fig.update_layout(
            template="plotly_dark",
            height=520,
            xaxis_rangeslider_visible=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        l, r = st.columns(2)

        with l:

            st.markdown(
                "#### Recent confirmed swing references"
            )

            if len(sh):
                st.write(
                    "Latest swing high:",
                    float(sh.high.iloc[-1])
                )

            if len(sl):
                st.write(
                    "Latest swing low:",
                    float(sl.low.iloc[-1])
                )

        with r:

            st.markdown(
                "#### Recent FVG candidates"
            )

            for item in gaps[-5:]:

                st.write(
                    f"{item[0]}: "
                    f"{item[1]:,.4f} – {item[2]:,.4f}"
                )

            if not gaps:
                st.write(
                    "No recent three-candle gap found."
                )

        st.caption(
            "Mechanical approximations only. "
            "These are not verified institutional order flow or trade signals."
        )

        st.download_button(
            "Download annotated CSV",
            d.to_csv(index=False),
            file_name=f"{market}_{timeframe}_analysis.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(str(e))


# --------------------------------------------------
# SCREENSHOT ANALYSIS WITH GEMINI AI
# --------------------------------------------------

if images:

    st.subheader("Screenshot Analysis")

    if len(images) > 4:

        st.error(
            "Please upload a maximum of 4 screenshots."
        )

        st.stop()

    for i, img in enumerate(images):

        st.markdown(
            f"### Screenshot {i + 1}: {img.name}"
        )

        st.image(
            img,
            use_container_width=True
        )

    gemini_key = get_secret("GEMINI_API_KEY")

    if gemini_key:

        if st.button(
            "Analyse Screenshots with AI",
            key="analyse_all_screenshots"
        ):

            try:

                from google import genai
                from google.genai import types

                client = genai.Client(
                    api_key=gemini_key
                )

                for i, img in enumerate(images):

                    st.markdown(
                        f"## AI Analysis — Screenshot {i + 1}"
                    )

                    prompt = (

                        f"Analyse this {market} "
                        f"{timeframe} trading chart "
                        "for educational purposes. "

                        "Describe only what is actually visible: "
                        "trend and price structure, possible swing points, "
                        "liquidity areas, market-structure shifts "
                        "and fair-value-gap candidates. "

                        "Do not invent unreadable prices or claim "
                        "access to live data, order flow, funding "
                        "or liquidation data. "

                        "Separate observations from hypotheses. "

                        "Give bullish and bearish conditional scenarios, "
                        "what would invalidate each scenario, "
                        "and say when the screenshot is insufficient. "

                        "Do not present a guaranteed prediction "
                        "or an instruction to enter a trade."

                    )

                    response = client.models.generate_content(

                        model=get_secret(
                            "GEMINI_MODEL",
                            "gemini-3.5-flash-lite"
                        ),

                        contents=[

                            prompt,

                            types.Part.from_bytes(
                                data=img.getvalue(),
                                mime_type=img.type or "image/png"
                            )

                        ]
                    )

                    st.markdown(
                        response.text
                        or "The model returned no text. Please try again."
                    )

                    st.divider()

            except Exception as e:

                st.error(
                    f"Gemini request failed: {e}"
                )

    else:

        st.warning(
            "To enable AI screenshot commentary, "
            "add GEMINI_API_KEY in "
            "Streamlit App settings → Secrets."
        )


# --------------------------------------------------
# RISK CALCULATOR
# --------------------------------------------------

st.divider()

st.subheader("Risk Calculator")

risk_amount = balance * (risk / 100)

st.metric(
    "Maximum planned risk (INR)",
    f"₹{risk_amount:,.2f}"
)

st.caption(
    "Position sizing requires an entry price, stop-loss "
    "and contract specifications. Leverage alone does not "
    "determine your acceptable trade risk."
)


# --------------------------------------------------
# LIMITATIONS
# --------------------------------------------------

st.divider()

st.markdown("### V1 limitations")

st.write(
    "No live market feed, order book, funding, "
    "liquidation heatmap, backtesting, or order execution yet. "
    "Always verify levels on your exchange."
)

st.caption(
    "Keep API keys private. This app never requests "
    "exchange trading credentials. Gemini API availability "
    "and limits depend on Google's current policy."
)
