
"""
Ai trading chat bot — XAUUSD Autonomous Market Intelligence (Python Edition)
Built with Streamlit, Pandas, NumPy, Plotly, and Google GenAI (optional).

How to run:
    pip install streamlit pandas numpy plotly requests
    streamlit run app.py
"""

import time
import math
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# =============================================================================
# 1. PAGE CONFIGURATION & DARK GLASSMORPHIC THEME STYLING
# =============================================================================
st.set_page_config(
    page_title="Ai trading chat bot — XAUUSD Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark theme polish via Streamlit's markdown container
st.markdown(
    """
    <style>
    /* Deep Cosmic Dark Canvas — Zero White Backgrounds Anywhere */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
        background: radial-gradient(circle at 12% 8%, rgba(245, 158, 11, 0.16) 0%, transparent 42%),
                    radial-gradient(circle at 88% 85%, rgba(6, 182, 212, 0.16) 0%, transparent 45%),
                    radial-gradient(circle at 50% 45%, rgba(168, 85, 247, 0.08) 0%, transparent 55%),
                    #070b14 !important;
        color: #f8fafc !important;
    }

    /* Multicolor Accent Sidebar */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #0d1324 0%, #090e1c 100%) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.35) !important;
    }

    /* Vibrant Multicolor Headings & Crisp Text */
    .stApp h1 {
        background: linear-gradient(90deg, #fde047, #f59e0b, #38bdf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }
    .stApp h2, .stApp h3 {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #fbbf24 !important;
    }
    .stApp p, .stApp span, .stApp label, .stApp li,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #f1f5f9 !important;
    }

    /* Multicolor Neon-Bordered Metric Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #131c31 0%, #0c1222 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-top: 3px solid #f59e0b !important;
        padding: 16px 18px !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5) !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #7dd3fc !important;
        font-size: 13px !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] div {
        color: #fde047 !important;
        font-size: 26px !important;
        font-weight: 800 !important;
    }
    /* Fix Metric Delta Pills (No Light Pill Background!) */
    [data-testid="stMetricDelta"] {
        background-color: rgba(16, 185, 129, 0.16) !important;
        border: 1px solid rgba(16, 185, 129, 0.45) !important;
        padding: 3px 10px !important;
        border-radius: 999px !important;
        width: fit-content !important;
    }
    [data-testid="stMetricDelta"] div,
    [data-testid="stMetricDelta"] span,
    [data-testid="stMetricDelta"] p {
        color: #34d399 !important;
        font-weight: 700 !important;
        font-size: 12px !important;
    }
    [data-testid="stMetricDelta"] svg {
        fill: #34d399 !important;
        color: #34d399 !important;
    }

    /* Eliminate White from ALL Inputs, Number Steppers, Selectboxes & Popovers */
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"],
    input, textarea,
    [data-testid="stNumberInput"] div,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] div,
    [data-testid="stTextInput"] input {
        background-color: #111a2e !important;
        color: #f8fafc !important;
        border-color: rgba(56, 189, 248, 0.45) !important;
        border-radius: 8px !important;
    }
    /* Bright Readable Placeholder Text in Chat & Inputs */
    input::placeholder, textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #94a3b8 !important;
        opacity: 1 !important;
    }
    /* Number Input +/- Stepper Buttons & Password Eye Button (No White!) */
    [data-testid="stNumberInput"] button,
    [data-testid="stTextInput"] button {
        background-color: #1e293b !important;
        color: #fbbf24 !important;
        border-color: rgba(56, 189, 248, 0.35) !important;
    }
    [data-testid="stNumberInput"] button:hover,
    [data-testid="stTextInput"] button:hover {
        background-color: #0284c7 !important;
        color: #ffffff !important;
    }
    div[data-baseweb="select"] span, div[data-baseweb="select"] svg {
        color: #38bdf8 !important;
        fill: #38bdf8 !important;
    }
    /* Dropdown Popover Menu (No White!) */
    div[data-baseweb="popover"], div[data-baseweb="popover"] > div,
    ul[role="listbox"], ul[role="listbox"] li {
        background-color: #111a2e !important;
        color: #f8fafc !important;
    }
    ul[role="listbox"] li:hover, ul[role="listbox"] li[aria-selected="true"] {
        background-color: #1d4ed8 !important;
        color: #fde047 !important;
    }

    /* Multicolor Secondary Buttons & Download Buttons */
    .stButton > button[kind="secondary"],
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, #162447, #1f2937) !important;
        color: #38bdf8 !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    .stButton > button[kind="secondary"]:hover,
    [data-testid="stDownloadButton"] > button:hover {
        background: linear-gradient(135deg, #0284c7, #7c3aed) !important;
        color: #fde047 !important;
        border-color: #c084fc !important;
    }

    /* Glowing Gold-Amber-Coral Primary CTA Button */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #f59e0b, #fbbf24, #f97316) !important;
        color: #070b14 !important;
        font-weight: 800 !important;
        font-size: 15px !important;
        border-radius: 12px !important;
        border: none !important;
        box-shadow: 0 4px 20px rgba(245, 158, 11, 0.45) !important;
    }
    .stButton > button[kind="primary"] p {
        color: #070b14 !important;
        font-weight: 800 !important;
    }

    /* Multicolor Chat Container, Bubbles & Bottom Chat Input Bar (Zero White!) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #0c1322 !important;
        border: 1px solid rgba(168, 85, 247, 0.35) !important;
        border-radius: 14px !important;
    }
    [data-testid="stChatMessage"] {
        background: linear-gradient(135deg, #151f38 0%, #10172a 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-left: 4px solid #c084fc !important;
        border-radius: 12px !important;
        padding: 14px !important;
    }
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {
        color: #f1f5f9 !important;
        font-size: 14px !important;
    }
    [data-testid="stChatMessage"] strong {
        color: #fbbf24 !important;
    }
    [data-testid="stChatInput"], [data-testid="stChatInput"] > div {
        background-color: #111a2e !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 12px !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: #111a2e !important;
        color: #f8fafc !important;
    }
    [data-testid="stChatInput"] button {
        background-color: #f59e0b !important;
        color: #070b14 !important;
        border-radius: 8px !important;
    }

    /* Dark Alerts (Success / Warning / Error) — No White Tint */
    [data-testid="stAlert"] {
        background-color: #111c33 !important;
        border: 1px solid rgba(251, 191, 36, 0.45) !important;
        color: #fde047 !important;
        border-radius: 10px !important;
    }
    [data-testid="stAlert"] p {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }

    /* Dark DataFrame / Tables — No White Background */
    [data-testid="stDataFrame"], [data-testid="stDataFrame"] > div {
        background-color: #0e1628 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-radius: 10px !important;
    }

    .dark-table-wrap {
        max-height: 340px;
        overflow: auto;
        border-radius: 12px;
        border: 1px solid rgba(56, 189, 248, 0.35);
        background: #0c1322;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }
    .dark-table {
        width: 100%;
        border-collapse: collapse;
        font-family: monospace;
        font-size: 13px;
        color: #f1f5f9;
    }
    .dark-table th {
        position: sticky;
        top: 0;
        background: linear-gradient(90deg, #131e36, #192644);
        color: #fbbf24;
        text-align: left;
        padding: 11px 14px;
        border-bottom: 1px solid rgba(56, 189, 248, 0.4);
        font-weight: 700;
        white-space: nowrap;
    }
    .dark-table td {
        padding: 9px 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        white-space: nowrap;
    }
    .dark-table tr:nth-child(even) {
        background-color: rgba(255, 255, 255, 0.02);
    }
    .dark-table tr:hover {
        background-color: rgba(56, 189, 248, 0.12);
    }

    /* Multicolor Tabs */
    button[data-baseweb="tab"] {
        background-color: transparent !important;
    }
    button[data-baseweb="tab"] p {
        color: #94a3b8 !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #fbbf24 !important;
    }

    .signal-box {
        padding: 20px;
        border-radius: 14px;
        border: 1px solid rgba(192, 132, 252, 0.35);
        background: linear-gradient(135deg, #15203b 0%, #0d1426 100%);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 2. SESSION STATE INITIALIZATION (ENCAPSULATED VAULT & APP STATE)
# =============================================================================
def init_session_state() -> None:
    """Initializes persistent volatile session state for the trading dashboard."""
    if "api_key" not in st.session_state:
        st.session_state.api_key = ""
    if "timeframe" not in st.session_state:
        st.session_state.timeframe = "M15"
    if "scenario" not in st.session_state:
        st.session_state.scenario = "LIVE"
    if "execution_mode" not in st.session_state:
        st.session_state.execution_mode = "Paper Mode"
    if "risk_config" not in st.session_state:
        st.session_state.risk_config = {
            "lot_size": 0.05,
            "sl_points": 500,
            "tp_points": 1000,
            "strictness": "BALANCED",
        }
    if "candles" not in st.session_state:
        st.session_state.candles = {}
    if "audit_log" not in st.session_state:
        st.session_state.audit_log = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **Ai trading chat bot** (Python Edition). I monitor **XAUUSD** "
                    "across 4-Hour trend structure and 15-Minute entry candles.\n\n"
                    "Ask me whether you should **BUY, SELL, or HOLD** gold right now, request exact "
                    "Stop-Loss / Take-Profit targets, or simulate risk sizing for your account."
                ),
            }
        ]
    if "latest_decision" not in st.session_state:
        st.session_state.latest_decision = None


# =============================================================================
# 3. SYNTHETIC MULTI-TIMEFRAME XAUUSD DATA & INDICATOR ENGINE
# =============================================================================
def generate_timeframe_candles(tf: str, count: int = 50, regime: str = "LIVE") -> pd.DataFrame:
    """Generates realistic OHLCV candlestick data for XAUUSD across M15, H1, or H4."""
    step_minutes = {"M15": 15, "H1": 60, "H4": 240}.get(tf, 15)
    volatility = {"M15": 2.4, "H1": 4.8, "H4": 9.5}.get(tf, 2.4)
    now = datetime.utcnow()

    base_prices = {
        "LIVE": 2676.00,
        "BULLISH": 2664.00,
        "BEARISH": 2698.00,
        "SIDEWAYS": 2683.50,
    }
    price = base_prices.get(regime, 2676.00)
    rows = []

    # Deterministic seed per regime + timeframe so charts stay stable until refreshed
    rng = random.Random(f"{tf}-{regime}")

    for i in range(count - 1, -1, -1):
        ts = now - timedelta(minutes=i * step_minutes)
        if regime == "BULLISH":
            drift = (count - i) * (0.035 if tf == "M15" else 0.09)
        elif regime == "BEARISH":
            drift = -(count - i) * (0.035 if tf == "M15" else 0.09)
        elif regime == "SIDEWAYS":
            drift = math.sin(i * 0.5) * 0.35
        else:
            drift = math.sin(i * 0.25) * 0.25 + 0.12

        open_p = round(price, 2)
        delta = (rng.random() - 0.48) * volatility + drift
        close_p = round(open_p + delta, 2)
        high_p = round(max(open_p, close_p) + rng.random() * (volatility * 0.65), 2)
        low_p = round(min(open_p, close_p) - rng.random() * (volatility * 0.65), 2)
        volume = rng.randint(1400, 4300)

        rows.append(
            {
                "Timestamp (UTC)": ts.strftime("%Y-%m-%d %H:%M"),
                "Open": open_p,
                "High": high_p,
                "Low": low_p,
                "Close": close_p,
                "Volume": volume,
            }
        )
        price = close_p

    df = pd.DataFrame(rows)
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean().round(2)
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean().round(2)
    return df


def compute_indicators(df: pd.DataFrame, regime: str) -> dict:
    """Computes RSI(14), MACD(12,26), ATR(14), and Support/Resistance levels."""
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]

    if pd.isna(loss) or loss == 0:
        rsi = 55.0
    else:
        rs = gain / loss
        rsi = round(100 - (100 / (1 + rs)), 1)

    if regime == "BULLISH":
        rsi = max(rsi, 66.8)
    elif regime == "BEARISH":
        rsi = min(rsi, 32.4)
    elif regime == "SIDEWAYS":
        rsi = 50.6

    ema12 = df["Close"].ewm(span=12, adjust=False).mean().iloc[-1]
    ema26 = df["Close"].ewm(span=26, adjust=False).mean().iloc[-1]
    macd = round(float(ema12 - ema26), 2)

    recent = df.tail(20)
    support = round(float(recent["Low"].min()), 2)
    resistance = round(float(recent["High"].max()), 2)
    atr = round(float((recent["High"] - recent["Low"]).tail(14).mean()), 2)

    bias_map = {
        "BULLISH": "Strong Bullish Trend",
        "BEARISH": "Bearish Breakdown",
        "SIDEWAYS": "Range-Bound Neutral",
        "LIVE": "H4 Bull / M15 Sync",
    }

    return {
        "rsi": rsi,
        "macd": macd,
        "atr": atr,
        "support": support,
        "resistance": resistance,
        "bias": bias_map.get(regime, "H4 Bull / M15 Sync"),
    }


# =============================================================================
# 4. AI DECISION ENGINE & DETERMINISTIC EXECUTION SAFETY GATE
# =============================================================================
def run_ai_market_analysis(df: pd.DataFrame, indicators: dict) -> dict:
    """Evaluates multi-timeframe telemetry and passes decision through the Risk Gate."""
    live_price = float(df["Close"].iloc[-1])
    rsi = indicators["rsi"]
    macd = indicators["macd"]
    support = indicators["support"]
    resistance = indicators["resistance"]

    cfg = st.session_state.risk_config
    regime = st.session_state.scenario
    lot_size = cfg["lot_size"]
    sl_offset = round(cfg["sl_points"] * 0.01, 2)
    tp_offset = round(cfg["tp_points"] * 0.01, 2)

    if regime == "BULLISH" or (rsi > 58 and macd > 0.8 and regime not in ("SIDEWAYS", "BEARISH")):
        signal = "BUY"
        confidence = 89 if regime == "BULLISH" else 76
        rationale = (
            f"Strong multi-timeframe bullish alignment detected on XAUUSD. H4 structure prints higher lows "
            f"while M15 momentum (MACD +{abs(macd):.2f}, RSI {rsi}) confirms buyers defending ${support:.2f}. "
            f"Long entry targets liquidity above ${resistance:.2f}."
        )
    elif regime == "BEARISH" or (rsi < 42 and macd < -0.8 and regime != "SIDEWAYS"):
        signal = "SELL"
        confidence = 88 if regime == "BEARISH" else 75
        rationale = (
            f"Bearish rejection confirmed below H4 supply zone (${resistance:.2f}). M15 candles show "
            f"accelerating downside momentum (RSI {rsi}, MACD {macd:.2f}), favoring short continuation "
            f"toward ${support:.2f}."
        )
    else:
        signal = "HOLD"
        confidence = 84
        rationale = (
            f"XAUUSD is trading mid-range between support (${support:.2f}) and resistance (${resistance:.2f}) "
            f"with neutral RSI ({rsi}). Risk-adjusted expectancy favors holding capital until directional "
            f"breakout confirmation."
        )

    min_conf_map = {"CONSERVATIVE": 78, "BALANCED": 68, "AGGRESSIVE": 58}
    min_conf = min_conf_map.get(cfg["strictness"], 68)

    if signal != "HOLD" and confidence < min_conf:
        rationale = (
            f"Raw bias leaned {signal} ({confidence}%), below your {cfg['strictness']} Risk Gate "
            f"threshold ({min_conf}%). Downgraded to HOLD to protect capital."
        )
        signal = "HOLD"

    entry = round(live_price, 2)
    sl = round(entry + sl_offset, 2) if signal == "SELL" else round(entry - sl_offset, 2)
    tp = round(entry - tp_offset, 2) if signal == "SELL" else round(entry + tp_offset, 2)

    if signal == "HOLD":
        gate_status = "AI Decision: HOLD. Risk Gate Active — No trade executed."
    elif st.session_state.execution_mode == "Paper Mode":
        gate_status = (
            f"AI Decision: {signal} ({lot_size} lots). Paper Mode Active — "
            f"Simulated order logged with SL ${sl:.2f} / TP ${tp:.2f}."
        )
    else:
        gate_status = (
            f"AI Decision: {signal} ({lot_size} lots). Live Signal Gate Armed — "
            f"Ready for broker execution with SL/TP protection."
        )

    now_str = datetime.now().strftime("%H:%M:%S")
    decision = {
        "time": now_str,
        "symbol": "XAUUSD",
        "tf": st.session_state.timeframe,
        "signal": signal,
        "confidence": confidence,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "rationale": rationale,
        "gate_status": gate_status,
    }

    st.session_state.latest_decision = decision
    st.session_state.audit_log.insert(0, decision)
    return decision


# =============================================================================
# 5. INTERACTIVE PLOTLY CANDLESTICK CHART
# =============================================================================
def build_candlestick_chart(
    df: pd.DataFrame, indicators: dict, show_ema20: bool, show_ema50: bool, show_sr: bool
) -> go.Figure:
    """Constructs an interactive Plotly candlestick chart with EMA and S/R overlays."""
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df["Timestamp (UTC)"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="XAUUSD",
            increasing_line_color="#10b981",
            decreasing_line_color="#f43f5e",
        )
    )

    if show_ema20:
        fig.add_trace(
            go.Scatter(
                x=df["Timestamp (UTC)"],
                y=df["EMA20"],
                mode="lines",
                name="EMA 20",
                line=dict(color="#22d3ee", width=1.6),
            )
        )

    if show_ema50:
        fig.add_trace(
            go.Scatter(
                x=df["Timestamp (UTC)"],
                y=df["EMA50"],
                mode="lines",
                name="EMA 50",
                line=dict(color="#c084fc", width=1.6),
            )
        )

    if show_sr:
        fig.add_hline(
            y=indicators["resistance"],
            line_dash="dash",
            line_color="rgba(244, 63, 94, 0.75)",
            annotation_text=f"Resistance ${indicators['resistance']:.2f}",
            annotation_position="top left",
        )
        fig.add_hline(
            y=indicators["support"],
            line_dash="dash",
            line_color="rgba(16, 185, 129, 0.75)",
            annotation_text=f"Support ${indicators['support']:.2f}",
            annotation_position="bottom left",
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(12, 16, 28, 0.6)",
        plot_bgcolor="rgba(12, 16, 28, 0.6)",
        xaxis_rangeslider_visible=False,
        height=410,
        margin=dict(l=12, r=12, t=28, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# =============================================================================
# 6. AI GOLD COPILOT CHAT ENGINE (GEMINI API + QUANTITATIVE FALLBACK)
# =============================================================================
def query_ai_copilot(user_prompt: str, live_price: float, indicators: dict, decision: dict) -> str:
    """Queries Gemini API if a key is provided in the sidebar vault, else uses local quant engine."""
    cfg = st.session_state.risk_config
    api_key = st.session_state.api_key.strip()

    if api_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-3-flash-preview:generateContent?key={api_key}"
            )
            context = (
                f"Instrument: XAUUSD | Live Spot: ${live_price:.2f} | TF: {st.session_state.timeframe}\n"
                f"RSI(14): {indicators['rsi']} | MACD: {indicators['macd']} | ATR(14): ${indicators['atr']}\n"
                f"Support: ${indicators['support']} | Resistance: ${indicators['resistance']}\n"
                f"Latest AI Decision: {decision['signal']} ({decision['confidence']}% conf) | "
                f"Entry: ${decision['entry']}, SL: ${decision['sl']}, TP: ${decision['tp']}\n"
                f"User Risk Config: Lot {cfg['lot_size']}, SL {cfg['sl_points']} pts, TP {cfg['tp_points']} pts."
            )
            payload = {
                "contents": [{"parts": [{"text": f"{context}\n\nTrader Question: {user_prompt}"}]}],
                "systemInstruction": {
                    "parts": [
                        {
                            "text": (
                                "You are 'Ai trading chat bot', an institutional-grade XAUUSD quantitative "
                                "trading assistant. Always give a clear stance (BUY, SELL, or HOLD) backed "
                                "by the live XAUUSD metrics, exact Entry/SL/TP levels, and concise risk advice."
                            )
                        }
                    ]
                },
            }
            resp = requests.post(url, json=payload, timeout=12)
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                if text.strip():
                    return text.strip()
        except Exception:
            pass  # Gracefully fall back to built-in quantitative response

    # Built-in Quantitative Fallback Engine
    q = user_prompt.lower()
    dollar_risk = round(cfg["lot_size"] * cfg["sl_points"] * 1.0, 2)
    dollar_reward = round(cfg["lot_size"] * cfg["tp_points"] * 1.0, 2)

    if any(k in q for k in ("risk", "lot", "sl", "tp")):
        return (
            f"**XAUUSD Position & Risk Breakdown ({cfg['lot_size']} Lots)**\n"
            f"- **Current Price:** `${live_price:.2f}`\n"
            f"- **Stop Loss ({cfg['sl_points']} pts):** `${decision['sl']:.2f}` (Est. Risk: **-${dollar_risk}**)\n"
            f"- **Take Profit ({cfg['tp_points']} pts):** `${decision['tp']:.2f}` (Est. Reward: **+${dollar_reward}**)\n"
            f"- **ATR(14) Volatility:** `${indicators['atr']}` — keeps SL outside normal M15 noise."
        )

    if any(k in q for k in ("h4", "m15", "trend", "timeframe")):
        return (
            f"**Multi-Timeframe Structure (H4 vs M15)**\n"
            f"- **H4 Macro Context:** {indicators['bias']}, bounded by resistance at **${indicators['resistance']:.2f}** "
            f"and demand support at **${indicators['support']:.2f}**.\n"
            f"- **M15 Execution View:** RSI(14) reads **{indicators['rsi']}** with MACD at **{indicators['macd']:+.2f}**.\n"
            f"- **Actionable Stance:** **{decision['signal']}** — wait for clean M15 candle confirmation."
        )

    plan = (
        "Stay flat and protect capital until price breaks out of the current range."
        if decision["signal"] == "HOLD"
        else f"Entry near **${decision['entry']:.2f}** with protective SL at **${decision['sl']:.2f}** and TP at **${decision['tp']:.2f}**."
    )
    return (
        f"**Recommendation: {decision['signal']} XAUUSD** ({decision['confidence']}% Confidence)\n"
        f"- **Spot Price:** `${live_price:.2f}` | **RSI(14):** `{indicators['rsi']}`\n"
        f"- **Key Levels:** Support `${indicators['support']:.2f}` / Resistance `${indicators['resistance']:.2f}`\n"
        f"- **Plan:** {plan}"
    )


# =============================================================================
# 7. MAIN STREAMLIT DASHBOARD LAYOUT
# =============================================================================
def main() -> None:
    init_session_state()

    # --- SIDEBAR: API & RISK CONFIGURATION VAULT ---
    with st.sidebar:
        st.header("🛡️ API & Risk Gate Vault")
        st.caption("Credentials stay strictly in active Python session memory.")

        st.session_state.api_key = st.text_input(
            "Gemini API Key (Optional)",
            value=st.session_state.api_key,
            type="password",
            placeholder="Leave blank for built-in Quant Engine",
        )

        st.divider()
        st.subheader("Position & Risk Sizing")
        lot_size = st.number_input("Lot Size", min_value=0.01, max_value=10.0, value=0.05, step=0.01)
        sl_points = st.number_input("Stop Loss (points)", min_value=100, max_value=5000, value=500, step=50)
        tp_points = st.number_input("Take Profit (points)", min_value=100, max_value=10000, value=1000, step=50)
        strictness = st.selectbox(
            "Risk Gate Strictness",
            options=["CONSERVATIVE", "BALANCED", "AGGRESSIVE"],
            index=1,
        )

        st.session_state.risk_config = {
            "lot_size": lot_size,
            "sl_points": sl_points,
            "tp_points": tp_points,
            "strictness": strictness,
        }

        st.divider()
        st.session_state.execution_mode = st.radio(
            "Execution Mode",
            options=["Paper Mode", "Live Signal Gate"],
            index=0,
        )

    # --- TOP HEADER & LIVE XAUUSD TICKER RIBBON ---
    st.title("🤖 Ai trading chat bot")
    st.caption("XAUUSD Multi-Timeframe Quantitative Intelligence & Deterministic Risk Gate (Pure Python)")

    # Controls Row
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5 = st.columns([1.2, 1.4, 1, 1, 1])
    with ctrl_col1:
        st.session_state.timeframe = st.selectbox("Timeframe", ["M15", "H1", "H4"], index=0)
    with ctrl_col2:
        st.session_state.scenario = st.selectbox(
            "Market Regime",
            ["LIVE", "BULLISH", "BEARISH", "SIDEWAYS"],
            index=0,
        )
    with ctrl_col3:
        show_ema20 = st.checkbox("EMA 20", value=True)
    with ctrl_col4:
        show_ema50 = st.checkbox("EMA 50", value=True)
    with ctrl_col5:
        show_sr = st.checkbox("S/R Zones", value=True)

    # Generate Data & Indicators
    df = generate_timeframe_candles(st.session_state.timeframe, count=50, regime=st.session_state.scenario)
    indicators = compute_indicators(df, st.session_state.scenario)

    if st.session_state.latest_decision is None:
        run_ai_market_analysis(df, indicators)

    live_bid = float(df["Close"].iloc[-1])
    live_ask = round(live_bid + 0.22, 2)
    open_24h = 2665.77
    change_val = round(live_bid - open_24h, 2)
    change_pct = round((change_val / open_24h) * 100, 2)

    # Top Ticker Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("XAUUSD Bid / Ask", f"${live_bid:.2f} / ${live_ask:.2f}", f"{change_val:+.2f} ({change_pct:+.2f}%)")
    m2.metric("RSI (14)", f"{indicators['rsi']}", indicators["bias"])
    m3.metric("MACD (12,26,9)", f"{indicators['macd']:+.2f}", "Momentum")
    m4.metric("ATR (14) Volatility", f"${indicators['atr']:.2f}", f"Sup ${indicators['support']:.2f}")

    # --- MAIN WORKSPACE: LEFT (CHART + DECISION + LOGS) & RIGHT (AI CHAT) ---
    left_col, right_col = st.columns([1.65, 1.0], gap="large")

    with left_col:
        # Interactive Candlestick Chart
        fig = build_candlestick_chart(df, indicators, show_ema20, show_ema50, show_sr)
        st.plotly_chart(fig, use_container_width=True)

        # AI Decision Engine & Execution Gate
        st.subheader("⚡ AI Decision Engine & Execution Gate")
        if st.button("✨ RUN AI MARKET ANALYSIS", type="primary", use_container_width=True):
            with st.spinner("Synthesizing H4 trend structure + M15 entry candles..."):
                time.sleep(0.35)
                run_ai_market_analysis(df, indicators)

        decision = st.session_state.latest_decision
        sig_color = {"BUY": "#10b981", "SELL": "#f43f5e", "HOLD": "#f59e0b"}.get(decision["signal"], "#f59e0b")
        gate_bg = {
            "BUY": "rgba(16, 185, 129, 0.14)",
            "SELL": "rgba(244, 63, 94, 0.14)",
            "HOLD": "rgba(245, 158, 11, 0.14)",
        }.get(decision["signal"], "rgba(245, 158, 11, 0.14)")

        st.markdown(
            f"""
            <div class="signal-box" style="border-left: 5px solid {sig_color};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:28px; font-weight:800; color:{sig_color};">{decision['signal']}</span>
                    <span style="font-family:monospace; color:#cbd5e1;">Confidence: {decision['confidence']}% | {decision['time']}</span>
                </div>
                <p style="margin-top:8px; color:#e2e8f0; font-size:14px;">{decision['rationale']}</p>
                <div style="margin-top:10px; font-family:monospace; font-size:13px; color:#94a3b8;">
                    ENTRY: <b>${decision['entry']:.2f}</b> &nbsp;|&nbsp;
                    STOP LOSS: <b style="color:#f43f5e;">${decision['sl']:.2f}</b> &nbsp;|&nbsp;
                    TAKE PROFIT: <b style="color:#10b981;">${decision['tp']:.2f}</b>
                </div>
            </div>
            <div style="padding: 14px 18px; border-radius: 12px; background: {gate_bg}; border: 1px solid {sig_color}; color: #f8fafc; font-weight: 600; font-size: 14px; margin-bottom: 14px;">
                🛡️ {decision['gate_status']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Data Transparency & Audit Log Tabs
        def render_dark_table(dataframe: pd.DataFrame) -> None:
            headers = "".join(f"<th>{col}</th>" for col in dataframe.columns)
            rows_html = []
            for _, row in dataframe.iterrows():
                cells = []
                for col, val in row.items():
                    style = ""
                    if col == "High" or val == "BUY":
                        style = "color:#34d399; font-weight:700;"
                    elif col == "Low" or val == "SELL":
                        style = "color:#fb7185; font-weight:700;"
                    elif col in ("Close", "EMA20") or val == "HOLD":
                        style = "color:#fde047; font-weight:700;"
                    elif col in ("EMA50", "Volume"):
                        style = "color:#38bdf8;"
                    cells.append(f"<td style='{style}'>{val}</td>")
                rows_html.append(f"<tr>{''.join(cells)}</tr>")
            table_html = (
                f"<div class='dark-table-wrap'><table class='dark-table'>"
                f"<thead><tr>{headers}</tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table></div>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

        tab_ohlc, tab_audit = st.tabs(["📊 Raw OHLC Market Feed", f"📜 Signal Audit Log ({len(st.session_state.audit_log)})"])
        with tab_ohlc:
            render_dark_table(df.tail(12).iloc[::-1])

        with tab_audit:
            if st.session_state.audit_log:
                audit_df = pd.DataFrame(st.session_state.audit_log)
                render_dark_table(audit_df)
                csv_data = audit_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Export Signal Audit CSV",
                    data=csv_data,
                    file_name=f"XAUUSD_AI_Signals_{int(time.time())}.csv",
                    mime="text/csv",
                )

    with right_col:
        st.subheader("💬 AI Gold Copilot")

        # Quick Prompt Buttons
        qp1, qp2 = st.columns(2)
        quick_query = None
        if qp1.button("Buy, Hold or Sell now?", use_container_width=True):
            quick_query = "Should I buy, hold, or sell gold right now for maximum profit?"
        if qp2.button("Risk & Lot Sizing", use_container_width=True):
            quick_query = "Calculate SL, TP & risk for my configured lot size"

        # Scrollable Chat Container
        chat_box = st.container(height=540)
        with chat_box:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        user_input = st.chat_input("Ask about XAUUSD signal, entry, or risk...")
        active_prompt = quick_query or user_input

        if active_prompt:
            st.session_state.chat_history.append({"role": "user", "content": active_prompt})
            reply = query_ai_copilot(active_prompt, live_bid, indicators, st.session_state.latest_decision)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()


if __name__ == "__main__":
    main()
