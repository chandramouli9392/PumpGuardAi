```python
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from openai import OpenAI

# ---------------------------------------------------------
# STREAMLIT CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="PumpGuard AI",
    page_icon="🛠",
    layout="wide"
)

# ---------------------------------------------------------
# LOAD MODEL + SCALER + META
# ---------------------------------------------------------
MODEL_DIR = "model"
MODEL_PATH = f"{MODEL_DIR}/pump_model.pkl"
SCALER_PATH = f"{MODEL_DIR}/scaler.pkl"
META_PATH = f"{MODEL_DIR}/feature_meta.json"

if not all(os.path.exists(p) for p in [
    MODEL_PATH, SCALER_PATH, META_PATH
]):
    st.error(
        "Model files missing. Ensure /model contains "
        "pump_model.pkl, scaler.pkl and feature_meta.json."
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(META_PATH, "r") as f:
        meta = json.load(f)

    label_map = meta["label_map"]
    inv_label_map = {
        int(v): k for k, v in label_map.items()
    }

except Exception as e:
    st.error(f"ML model loading error: {e}")
    st.stop()


# ---------------------------------------------------------
# GROQ AI HYPOTHESIS GENERATOR
# ---------------------------------------------------------
def generate_hypothesis(
    vibration, temperature, current, status, risk
):

    try:
        api_key = st.secrets.get("GROQ_API_KEY", None)
    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return (
            "Groq API key missing.\n\n"
            "Fallback hypothesis:\n"
            "- High vibration: Misalignment or bearing wear\n"
            "- High temperature: Lubrication or cooling issue\n"
            "- High current: Motor overload or electrical fault"
        )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        prompt = f"""
You are a senior mechanical engineer specializing in
industrial pump failure diagnosis and predictive maintenance.

Analyze these pump sensor readings.

SENSOR INPUTS:
- Vibration: {vibration} mm/s
- Temperature: {temperature} °C
- Motor Current: {current} A

MACHINE LEARNING PREDICTION:
- Pump Status: {status}
- Failure Risk Score: {risk:.3f}

Provide a structured diagnostic report:

1. Most likely root cause.
2. Mechanical and electrical reasoning.
3. Three recommended maintenance actions.
4. Urgency level (Low / Medium / High / Critical).

Keep the explanation technically accurate and practical.

Treat the ML prediction as an estimate, not a confirmed
physical diagnosis. Do not invent sensor measurements.
"""

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are PumpGuard AI, an expert industrial "
                        "pump diagnostics and predictive maintenance assistant."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            max_completion_tokens=1200
        )

        answer = response.choices[0].message.content

        if not answer:
            return "Groq returned an empty response. Please try again."

        return answer

    except Exception as e:
        return (
            f"Groq API Error: {e}\n\n"
            "Fallback maintenance suggestions:\n"
            "- Inspect bearings and shaft alignment.\n"
            "- Check lubrication and cooling systems.\n"
            "- Verify motor load and electrical connections."
        )


# ---------------------------------------------------------
# HISTORY STATE
# ---------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []


def add_history(v, t, c, status, risk, hypothesis):

    st.session_state.history.append({
        "timestamp": int(time.time()),
        "vibration": float(v),
        "temperature": float(t),
        "current": float(c),
        "status": status,
        "risk": float(risk),
        "hypothesis": hypothesis
    })


def history_df():

    if not st.session_state.history:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "vibration",
                "temperature",
                "current",
                "status",
                "risk",
                "hypothesis"
            ]
        )

    df = pd.DataFrame(st.session_state.history)

    df["time"] = pd.to_datetime(
        df["timestamp"], unit="s"
    )

    return df


def clear_history():
    st.session_state.history = []


# ---------------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------------
st.title(
    "🛠 PumpGuard AI — Intelligent Pump Health Analyzer"
)

st.markdown(
    "Predict pump health, failure risk, and view visual "
    "dashboards powered by Machine Learning and Groq AI."
)


# ---------------------------------------------------------
# INPUT AREA
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns([2, 2, 2, 1])

vibration = col1.number_input(
    "Vibration (mm/s)",
    min_value=0.0,
    step=0.1,
    value=3.0
)

temperature = col2.number_input(
    "Temperature (°C)",
    min_value=0.0,
    step=0.1,
    value=35.0
)

current = col3.number_input(
    "Motor Current (A)",
    min_value=0.0,
    step=0.1,
    value=6.0
)

analyze = col4.button("🔍 Analyze")


# ---------------------------------------------------------
# ANALYSIS BLOCK
# ---------------------------------------------------------
if analyze:

    try:
        X = np.array([
            [vibration, temperature, current]
        ])

        X_scaled = scaler.transform(X)

        proba = model.predict_proba(X_scaled)[0]

        # Correctly map probabilities to model classes
        classes = model.classes_

        idx = int(np.argmax(proba))

        predicted_class = classes[idx]

        status = inv_label_map[int(predicted_class)]

        # Get CRITICAL probability using its actual class label
        critical_class = label_map.get("CRITICAL")

        if critical_class is not None:
            class_positions = np.where(
                classes == critical_class
            )[0]

            risk = (
                float(proba[class_positions[0]])
                if len(class_positions) > 0
                else float(max(proba))
            )
        else:
            risk = float(max(proba))

        color = {
            "HEALTHY": "green",
            "WARNING": "orange",
            "CRITICAL": "red"
        }.get(status, "black")

        st.markdown(
            f"## Pump Status: "
            f"<span style='color:{color}'>{status}</span>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"### Failure Risk Score: **{risk:.3f}**"
        )

        # -------------------------------------------------
        # GROQ AI HYPOTHESIS
        # -------------------------------------------------
        st.subheader("🤖 AI-Generated Hypothesis")

        with st.spinner(
            "Groq GPT-OSS 120B is analyzing pump sensor readings..."
        ):

            hypothesis = generate_hypothesis(
                vibration,
                temperature,
                current,
                status,
                risk
            )

        st.write(hypothesis)

        # -------------------------------------------------
        # MAINTENANCE RECOMMENDATIONS
        # -------------------------------------------------
        st.subheader("🔧 Maintenance Recommendations")

        recs = []

        if vibration > 6:
            recs.append(
                "• Inspect bearings & alignment (high vibration)."
            )

        if temperature > 70:
            recs.append(
                "• Check lubrication & cooling system (overheating)."
            )

        if current > 12:
            recs.append(
                "• Inspect motor load or electrical faults (high current)."
            )

        if not recs:
            recs.append(
                "• No immediate issues detected — continue monitoring."
            )

        st.write("\n".join(recs))

        add_history(
            vibration,
            temperature,
            current,
            status,
            risk,
            hypothesis
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
st.header("📊 Graphical Analysis Dashboard")

df = history_df()

if df.empty:

    st.info(
        "Perform at least one analysis to populate the dashboard."
    )

else:

    # SCATTER PLOT
    st.subheader("Vibration vs Risk")

    st.altair_chart(
        alt.Chart(df).mark_circle(size=80).encode(
            x="vibration",
            y="risk",
            color="status",
            tooltip=[
                "time",
                "vibration",
                "temperature",
                "current",
                "status",
                "risk"
            ]
        ).interactive(),
        use_container_width=True
    )

    # TIME SERIES
    st.subheader("Risk Over Time")

    st.altair_chart(
        alt.Chart(df).mark_line(point=True).encode(
            x="time:T",
            y="risk:Q",
            color="status:N",
            tooltip=[
                "time",
                "risk",
                "status"
            ]
        ).interactive(),
        use_container_width=True
    )

    # HISTOGRAM
    st.subheader("Risk Distribution")

    st.altair_chart(
        alt.Chart(df).mark_bar().encode(
            alt.X(
                "risk:Q",
                bin=alt.Bin(maxbins=12)
            ),
            y="count()",
            color="status:N"
        ),
        use_container_width=True
    )

    # HISTORY TABLE
    st.subheader("History Table")

    status_filter = st.multiselect(
        "Filter by status",
        df["status"].unique(),
        default=df["status"].unique()
    )

    st.dataframe(
        df[df["status"].isin(status_filter)],
        use_container_width=True
    )


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:

    st.header("⚙️ Controls")

    if st.button("Clear History"):

        clear_history()

        st.success("History cleared.")

    if not df.empty:

        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            "pumpguard_history.csv",
            "text/csv"
        )

    st.markdown("---")

    st.caption(
        "🤖 AI Engine: Groq (GPT-OSS 120B)"
    )

    st.markdown("— PumpGuard AI by Tenet Σ")
```
