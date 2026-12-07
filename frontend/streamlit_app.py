"""Streamlit frontend for the AG News classification API.

Two modes:

* Single model - classify one headline with one model.
* Compare models - run the same headline through several models and compare
  predictions, confidence, latency and class probabilities.
"""

import time

import pandas as pd
import requests
import streamlit as st

DEFAULT_MODELS = ["deberta", "distilbert", "bert", "roberta", "albert", "electra"]
LABEL_ORDER = ["World", "Sports", "Business", "Sci/Tech"]

SAMPLES = {
    "Sports": "Manchester United beat Chelsea 2-0 in the Premier League.",
    "Business": "Stocks surge as tech earnings beat expectations.",
    "Sci/Tech": "NASA launches a new Mars rover to search for signs of ancient life.",
    "World": "Election results spark protests in the capital.",
}

st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="wide")


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health(api_url: str) -> dict | None:
    """Return the API health payload, or None when the API is unreachable."""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def predict(api_url: str, text: str, model: str) -> tuple[dict | None, float, str | None]:
    """Call /predict and return (result, latency_ms, error_message)."""
    started = time.perf_counter()
    try:
        response = requests.post(
            f"{api_url}/predict",
            json={"text": text, "model": model},
            timeout=120,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", "")
            except ValueError:
                detail = response.text[:200]
            return None, latency_ms, f"HTTP {response.status_code}: {detail or response.reason}"
        return response.json(), latency_ms, None
    except requests.RequestException as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return None, latency_ms, f"Could not reach the API: {exc}"


def ordered_probabilities(probabilities: dict) -> dict:
    """Order the four AG News labels consistently, keeping unknown labels last."""
    labels = [label for label in LABEL_ORDER if label in probabilities]
    labels += [label for label in probabilities if label not in labels]
    return {label: probabilities[label] for label in labels}


st.title("📰 AG News Topic Classifier")
st.caption(
    "Classify a headline with one fine-tuned Transformer, or compare several side by side."
)

# ---------------------------------------------------------------- sidebar
api_url = st.sidebar.text_input("API base URL", "http://127.0.0.1:8000").rstrip("/")

if st.sidebar.button("Refresh API status"):
    fetch_health.clear()

health = fetch_health(api_url)
if health is None:
    st.sidebar.error(
        "API not reachable. Start it from the project root with:\n\n"
        "`uvicorn api.app:app --port 8000`"
    )
    available_models = DEFAULT_MODELS
else:
    loaded = sorted(health.get("loaded_models", []))
    st.sidebar.success(f"API online — {len(loaded)} model(s) loaded")
    st.sidebar.caption(", ".join(loaded) if loaded else "no models loaded")
    available_models = loaded or DEFAULT_MODELS

mode = st.sidebar.radio("Mode", ["Single model", "Compare models"])
st.sidebar.divider()
st.sidebar.caption(
    "Latency is measured client-side and includes network + inference time."
)

# ---------------------------------------------------------------- input
st.subheader("News text")

if "news_text" not in st.session_state:
    st.session_state.news_text = ""

sample_columns = st.columns(len(SAMPLES))
for column, (label, sample) in zip(sample_columns, SAMPLES.items()):
    if column.button(f"{label} sample", key=f"sample_{label}"):
        st.session_state.news_text = sample

text = st.text_area(
    "News text",
    key="news_text",
    height=160,
    placeholder="Paste a news headline or article here...",
)

if mode == "Single model":
    selected_model = st.selectbox("Choose model", available_models)
    run = st.button("Classify news", type="primary", key="classify")
else:
    selected_models = st.multiselect(
        "Models to compare", available_models, default=available_models
    )
    run = st.button("Compare models", type="primary", key="classify")

# ---------------------------------------------------------------- run
if run:
    if len(text.strip()) < 5:
        st.warning("Please enter at least 5 characters.")
    elif mode == "Single model":
        result, latency_ms, error = predict(api_url, text.strip(), selected_model)

        if error:
            st.error(error)
        else:
            st.success(f"Predicted category: **{result['predicted_category']}**")
            confidence_column, latency_column = st.columns(2)
            confidence_column.metric("Confidence", f"{result['confidence']:.1%}")
            latency_column.metric("Latency", f"{latency_ms:.0f} ms")

            probabilities = ordered_probabilities(result["probabilities"])
            st.subheader("Class probabilities")
            st.bar_chart(pd.Series(probabilities, name="probability"))
            st.dataframe(
                pd.DataFrame(
                    {
                        "category": list(probabilities),
                        "probability": [round(p, 4) for p in probabilities.values()],
                    }
                ),
                hide_index=True,
            )
    else:
        if not selected_models:
            st.warning("Select at least one model to compare.")
        else:
            rows = []
            probability_rows = {}
            failures = []

            progress = st.progress(0.0, text="Running models...")
            for index, model in enumerate(selected_models, start=1):
                result, latency_ms, error = predict(api_url, text.strip(), model)
                progress.progress(
                    index / len(selected_models), text=f"Ran {model} ({index}/{len(selected_models)})"
                )
                if error:
                    failures.append((model, error))
                    continue

                rows.append(
                    {
                        "model": model,
                        "category": result["predicted_category"],
                        "confidence (%)": round(result["confidence"] * 100, 2),
                        "latency (ms)": round(latency_ms, 1),
                    }
                )
                probability_rows[model] = ordered_probabilities(result["probabilities"])
            progress.empty()

            for model, error in failures:
                st.warning(f"**{model}** failed — {error}")

            if rows:
                results = pd.DataFrame(rows)
                st.subheader("Predictions")
                st.dataframe(results, hide_index=True)

                votes = results["category"].value_counts()
                top_category, top_count = votes.index[0], int(votes.iloc[0])
                st.info(
                    f"{top_count} of {len(rows)} model(s) agree: **{top_category}**"
                )

                st.subheader("Class probabilities by model")
                chart = pd.DataFrame(probability_rows).T
                st.bar_chart(chart, height=420)

                with st.expander("Raw probabilities"):
                    st.dataframe(chart.round(4))
