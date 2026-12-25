import re
import json
import html

import pandas as pd
import streamlit as st

from pathlib import Path
from src.absa_pipeline_custom import analyze_review_custom


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ABSA Explorer",
    page_icon="🔍",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent

SENTIMENTS = [
    "positive",
    "negative",
    "neutral",
]

COLORS = {
    "positive": ("#DCFCE7", "#166534"),
    "negative": ("#FEE2E2", "#991B1B"),
    "neutral": ("#E2E8F0", "#334155"),
}

EXAMPLES = {
    "Restaurant": (
        "The food was delicious but the service was terrible. "
        "The prices were reasonable and the atmosphere was lovely."
    ),
    "Laptop": (
        "The battery life is excellent, but the keyboard is uncomfortable. "
        "The screen is beautiful and the speakers are disappointing."
    ),
    "Mixed sentiments": (
        "The staff was friendly. The food was disappointing. "
        "The restaurant is located near the city centre."
    )
}


# ==========================================
# REVIEW PROCESSING
# ==========================================

def analyze_text(text):

    """Analyze multiple sentences while preserving character offsets."""

    boundaries = list(
        re.finditer(r"(?<=[.!?])\s+|\n+", text)
    )

    ranges = []
    start = 0

    for boundary in boundaries:

        ranges.append((start, boundary.start()))
        start = boundary.end()

    ranges.append((start, len(text)))

    results = []

    for start, end in ranges:

        segment = text[start:end]
        sentence = segment.strip()

        if not sentence:
            continue

        offset = start + len(segment) - len(segment.lstrip())

        predictions = analyze_review_custom(sentence)

        for prediction in predictions:

            results.append({
                **prediction,
                "start": prediction["start"] + offset,
                "end": prediction["end"] + offset
            })

    return results


def highlight_review(text, predictions):

    """Highlight detected aspects using sentiment colors."""

    parts = []
    cursor = 0

    sorted_predictions = sorted(
        predictions,
        key=lambda item: item["start"]
    )

    for item in sorted_predictions:

        start = item["start"]
        end = item["end"]

        if start < cursor or end > len(text):
            continue

        parts.append(
            html.escape(text[cursor:start])
        )

        background, foreground = COLORS.get(
            item["sentiment"],
            ("#E2E8F0", "#334155")
        )

        aspect = html.escape(text[start:end])
        sentiment = html.escape(item["sentiment"])

        parts.append(
            f'<span title="{sentiment}" '
            f'style="background:{background};'
            f'color:{foreground};'
            f'padding:3px 6px;'
            f'border-radius:5px;'
            f'font-weight:600;">'
            f'{aspect}</span>'
        )

        cursor = end

    parts.append(html.escape(text[cursor:]))

    return (
        '<div style="line-height:2.2;'
        'font-size:17px;white-space:pre-wrap;">'
        + "".join(parts)
        + "</div>"
    )


# ==========================================
# SESSION STATE
# ==========================================

if "review" not in st.session_state:
    st.session_state.review = EXAMPLES["Restaurant"]

if "analysis" not in st.session_state:
    st.session_state.analysis = None


def select_example(name):

    st.session_state.review = EXAMPLES[name]
    st.session_state.analysis = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("About the project")

    st.markdown("""
    **Aspect-Based Sentiment Analysis**

    An NLP system combining two fine-tuned BERT models:

    - Aspect Term Extraction (ATE)
    - Aspect Sentiment Classification (ASC)
    """)

    st.divider()

    st.subheader("Dataset")

    st.write("SemEval 2014 — Task 4")

    st.write("Restaurant and laptop reviews")

    st.divider()

    st.subheader("Supported sentiments")

    st.markdown("""
    🟢 Positive

    🔴 Negative

    ⚪ Neutral
    """)

    st.divider()

    st.caption(
        "The models perform best on short English "
        "reviews in their training domains."
    )

    st.caption(
        "Prediction confidence does not guarantee correctness."
    )

    st.link_button(
        "View GitHub repository",
        "https://github.com/tiphaaane/ABSA-project"
    )


# ==========================================
# MAIN HEADER
# ==========================================

st.title("ABSA Explorer")

st.caption(
    "Discover what customers like and dislike "
    "with aspect-based sentiment analysis."
)

analysis_tab, performance_tab = st.tabs([
    "Analyze a review",
    "Model performance"
])


# ==========================================
# TAB 1: REVIEW ANALYSIS
# ==========================================

with analysis_tab:

    st.subheader("Enter a customer review")

    st.caption("Try one of the examples or write your own review.")

    example_columns = st.columns(3)

    for column, name in zip(
        example_columns,
        EXAMPLES
    ):

        with column:

            st.button(
                name,
                key=f"example_{name}",
                on_click=select_example,
                args=(name,)
            )

    review = st.text_area(
        "Review",
        key="review",
        height=160,
        max_chars=2000
    )

    analyze_button = st.button(
        "Analyze review",
        type="primary"
    )

    if analyze_button:

        st.session_state.analysis = None

        if not review.strip():

            st.warning("Please enter a review.")

        else:

            try:

                with st.spinner(
                    "Extracting aspects and predicting sentiments..."
                ):

                    predictions = analyze_text(review)

                st.session_state.analysis = {
                    "text": review,
                    "predictions": predictions
                }

            except (OSError, ValueError, RuntimeError) as error:

                st.error("The review could not be analyzed.")

                st.write(str(error))

    analysis = st.session_state.analysis

    if analysis and analysis["text"] == review:

        predictions = analysis["predictions"]

        st.divider()

        st.subheader("Analysis results")

        if not predictions:

            st.info(
                "No explicit aspect terms were detected in this review."
            )

        else:

            df = pd.DataFrame(predictions)

            counts = (
                df["sentiment"]
                .value_counts()
                .reindex(SENTIMENTS, fill_value=0)
            )

            # Summary metrics
            columns = st.columns(1 + len(SENTIMENTS))

            columns[0].metric(
                "Total aspects",
                len(df)
            )

            for column, sentiment in zip(
                columns[1:],
                SENTIMENTS
            ):

                column.metric(
                    sentiment.capitalize(),
                    int(counts[sentiment])
                )

            st.divider()

            # Highlighted review
            st.subheader("Highlighted aspects")

            st.markdown(
                highlight_review(review, predictions),
                unsafe_allow_html=True
            )

            st.divider()

            left, right = st.columns([3, 2])

            with left:

                st.subheader("Detailed predictions")

                display_df = df[
                    ["aspect", "sentiment", "confidence"]
                ].copy()

                display_df["sentiment"] = (
                    display_df["sentiment"].str.capitalize()
                )

                display_df["confidence"] = (
                    display_df["confidence"]
                    .map(lambda value: f"{value:.1%}")
                )

                display_df.columns = [
                    "Aspect",
                    "Sentiment",
                    "Confidence"
                ]

                st.dataframe(
                    display_df,
                    hide_index=True
                )

                st.download_button(
                    label="Download predictions (CSV)",
                    data=df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="absa_predictions.csv",
                    mime="text/csv"
                )

            with right:

                st.subheader("Sentiment distribution")

                chart_data = counts.to_frame(
                    name="Number of aspects"
                )

                chart_data.index = (
                    chart_data.index.str.capitalize()
                )

                st.bar_chart(chart_data)


# ==========================================
# TAB 2: MODEL PERFORMANCE
# ==========================================

with performance_tab:

    st.subheader("Aspect extraction performance")

    ate_comparison = pd.DataFrame({
        "Model": ["CRF", "BERT"],
        "Precision": ["79.84%", "81.41%"],
        "Recall": ["71.16%", "83.94%"],
        "F1-score": ["75.25%", "82.65%"]
    })

    st.dataframe(
        ate_comparison,
        hide_index=True
    )

    st.caption(
        "Results obtained on the internal validation set."
    )

    figures_dir = PROJECT_ROOT / "reports" / "figures"

    validation_figure = (
        figures_dir / "crf_vs_bert_validation.png"
    )

    if validation_figure.exists():

        st.image(str(validation_figure))

    st.divider()

    st.subheader("Sentiment classification experiments")

    asc_metrics_path = PROJECT_ROOT / "reports" / "asc_experiment_metrics.json"
    if asc_metrics_path.exists():
        with open(asc_metrics_path, encoding="utf-8") as file:
            asc_metrics = json.load(file)

        st.caption(
            "Historical three-class experiments on laptop reviews, using annotated "
            "aspect terms. These scores are not end-to-end results."
        )

        def format_score(value):
            return "—" if value is None else f"{value:.2%}"

        asc_rows = [
            {
                "Model": result["model"],
                "Split": result["split"],
                "Examples": result["examples"],
                "Accuracy": format_score(result["accuracy"]),
                "Macro F1": format_score(result["macro_f1"]),
            }
            for result in asc_metrics["results"]
        ]
        st.dataframe(pd.DataFrame(asc_rows), hide_index=True)
        st.caption(
            "The internal test split is grouped by sentence; the inner validation "
            "split is at example level. The threshold comparisons are exploratory, "
            "and the deployed model uses argmax."
        )
    else:
        st.info("Historical sentiment experiment metrics are not available.")

    st.divider()

    st.subheader("Historical end-to-end evaluation (four-class prototype)")

    st.info(
        "These metrics were measured with the earlier four-class ASC model. "
        "The current application uses the three-class custom ASC model; "
        "its full end-to-end performance has not yet been measured on an "
        "independent held-out test set."
    )

    metrics_path = (
        PROJECT_ROOT / "reports" / "end_to_end_metrics.json"
    )

    if metrics_path.exists():

        with open(metrics_path, encoding="utf-8-sig") as file:

            metrics = json.load(file)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "ATE F1-score",
            f"{metrics['ate_metrics']['F1-score']:.2%}"
        )

        col2.metric(
            "End-to-end F1-score",
            f"{metrics['end_to_end_metrics']['F1-score']:.2%}"
        )

        col3.metric(
            "Matched sentiment accuracy",
            f"{metrics['matched_sentiment_accuracy']:.2%}"
        )

        end_to_end_figure = (
            figures_dir / "end_to_end_performance.png"
        )

        if end_to_end_figure.exists():

            st.image(str(end_to_end_figure))

        st.caption(
            "Historical four-class reference evaluated on the held-out internal test set; "
            "matched sentiment accuracy is conditional on correct aspect extraction."
        )

    else:

        st.info("End-to-end evaluation metrics are not available.")

    st.divider()

    st.subheader("Model limitations")

    st.markdown("""
    - Limited training data and domain coverage.
    - Class imbalance across sentiment classes.
    - Potential errors in aspect boundaries.
    - Error propagation between the ATE and ASC models.
    - Reduced reliability on long or complex sentences.
    - Implicit aspects, conflict labels and repeated target occurrences are not reliably handled.
    - Model confidence is not a calibrated probability of correctness.
    """)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ABSA Project | BERT + CRF | SemEval 2014"
)
