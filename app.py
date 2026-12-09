import os, base64
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="AI Trading Analyst", page_icon="📈", layout="wide")
st.title("📈 AI Trading Analyst")
st.caption("Manual-analysis workspace · BTCUSD / ETHUSD / XAUUSD")
with st.sidebar:
    st.header("Workspace")
    market=st.selectbox("Market",["BTCUSD","ETHUSD","XAUUSD"])
    timeframe=st.selectbox("Timeframe",["5m","15m","1h"])
    st.divider()
    st.subheader("Risk settings")
    balance=st.number_input("Account balance (INR)",min_value=0.0,value=50000.0,step=1000.0)
    risk=st.number_input("Risk per trade (%)",min_value=0.1,max_value=5.0,value=0.5,step=0.1)
    leverage=st.number_input("Leverage (margin estimate only)",min_value=1.0,max_value=100.0,value=10.0)
st.info("V1 is analysis-only. It does not connect to an exchange or place orders.")
uploaded=st.file_uploader("Upload OHLC CSV (timestamp, open, high, low, close; volume optional)",type=["csv"])
image=st.file_uploader("Upload a chart screenshot (PNG/JPG)",type=["png","jpg","jpeg"])

def load_csv(file):
    df=pd.read_csv(file); df.columns=[c.strip().lower() for c in df.columns]
    required=["open","high","low","close"]
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError("Missing columns: "+", ".join(missing))
    if "timestamp" not in df: df["timestamp"]=range(len(df))
    for c in required: df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=required).reset_index(drop=True)
    if len(df)<10: raise ValueError("Upload at least 10 valid candles.")
    return df

def analyse(df):
    d=df.copy(); d["swing_high"]=False; d["swing_low"]=False
    for i in range(2,len(d)-2):
        d.loc[i,"swing_high"]=d.high.iloc[i]==d.high.iloc[i-2:i+3].max()
        d.loc[i,"swing_low"]=d.low.iloc[i]==d.low.iloc[i-2:i+3].min()
    sh=d[d.swing_high]; sl=d[d.swing_low]
    bias="Neutral"
    if len(sh)>=2 and len(sl)>=2:
        if sh.high.iloc[-1]>sh.high.iloc[-2] and sl.low.iloc[-1]>sl.low.iloc[-2]: bias="Bullish structure"
        elif sh.high.iloc[-1]<sh.high.iloc[-2] and sl.low.iloc[-1]<sl.low.iloc[-2]: bias="Bearish structure"
    gaps=[]
    for i in range(max(2,len(d)-30),len(d)):
        if d.low.iloc[i]>d.high.iloc[i-2]: gaps.append(("Bullish FVG approximation",float(d.high.iloc[i-2]),float(d.low.iloc[i])))
        if d.high.iloc[i]<d.low.iloc[i-2]: gaps.append(("Bearish FVG approximation",float(d.high.iloc[i]),float(d.low.iloc[i-2])))
    return d,bias,sh,sl,gaps

if uploaded:
    try:
        df=load_csv(uploaded); d,bias,sh,sl,gaps=analyse(df)
        a,b,c=st.columns(3); a.metric("Latest close",f"{df.close.iloc[-1]:,.4f}"); b.metric("Rule-based structure",bias); c.metric("Candles",len(df))
        fig=go.Figure([go.Candlestick(x=df.timestamp,open=df.open,high=df.high,low=df.low,close=df.close)])
        fig.update_layout(template="plotly_dark",height=520,xaxis_rangeslider_visible=False)
        st.plotly_chart(fig,use_container_width=True)
        l,r=st.columns(2)
        with l:
            st.markdown("#### Recent confirmed swing references")
            if len(sh): st.write("Latest swing high:",float(sh.high.iloc[-1]))
            if len(sl): st.write("Latest swing low:",float(sl.low.iloc[-1]))
        with r:
            st.markdown("#### Recent FVG candidates")
            for item in gaps[-5:]: st.write(f"{item[0]}: {item[1]:,.4f} – {item[2]:,.4f}")
            if not gaps: st.write("No recent three-candle gap found.")
        st.caption("Mechanical approximations only. These are not verified institutional order flow or trade signals.")
        st.download_button("Download annotated CSV",d.to_csv(index=False),file_name=f"{market}_{timeframe}_analysis.csv",mime="text/csv")
    except Exception as e: st.error(str(e))

if image:
    st.subheader("Screenshot analysis")
    st.image(image,use_container_width=True)
    if os.getenv("OPENAI_API_KEY"):
        if st.button("Analyse screenshot with AI"):
            try:
                from openai import OpenAI
                client=OpenAI()
                b64=base64.b64encode(image.getvalue()).decode()
                resp=client.responses.create(model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"),input=[{"role":"user","content":[
                    {"type":"input_text","text":f"Analyse this {market} {timeframe} trading chart for educational purposes. Describe only visible price structure, possible liquidity pools, MSS and FVG candidates. Label uncertainty. Do not invent unreadable prices. Give conditional scenarios and invalidation. This is not a trade signal."},
                    {"type":"input_image","image_url":f"data:{image.type or 'image/png'};base64,{b64}"}
                ]}])
                st.markdown(resp.output_text)
            except Exception as e: st.error(f"AI request failed: {e}")
    else: st.warning("To enable AI screenshot commentary, add your own OPENAI_API_KEY to a local .env file.")
st.divider()
st.markdown("### V1 limitations")
st.write("No live market feed, order book, funding, liquidation heatmap, backtesting, or order execution yet. Always verify levels on your exchange.")
st.caption("Keep API keys private. This app never requests exchange trading credentials.")
