"""
PRISM Frontend — Streamlit Dashboard (Phase 2 UI)

Launch with:
    streamlit run frontend/app.py
"""

import sys
from pathlib import Path

# Streamlit may launch this file without the repository root on sys.path.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from frontend.resources import (  # noqa: E402
    ROOT,
    repository_metrics,
    resource_status,
    usable_file,
)
from frontend.styles import inject_css, inject_sidebar_nav  # noqa: E402

st.set_page_config(
    page_title="PRISM — Patient Respiratory Intelligence System",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    """Main dashboard entrypoint."""
    inject_css()
    inject_sidebar_nav()

    # ---- Hero Section ----
    st.markdown(
        """
        <div style="padding: 2rem 0; text-align: center; background-image: linear-gradient(to bottom, rgba(13, 27, 42, 0.5), var(--prism-bg));">
            <h1 class="prism-title">🫁 PRISM</h1>
            <p class="prism-subtitle">Patient Respiratory Intelligence System for Monitoring</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hero_path = ROOT / "frontend/assets/hero.png"
    if usable_file(hero_path):
        st.image(hero_path, use_container_width=True)
    else:
        # Fallback if image not found
        st.info("Hero image not found.")

    st.markdown("<br><br>", unsafe_allow_html=True)

    # ---- Overview Metrics ----
    metrics = repository_metrics()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Segment metadata records",
            (
                f"{metrics['segments']:,}"
                if metrics["segments"] is not None
                else "Unavailable"
            ),
        )
    with col2:
        st.metric("Dataset adapters", str(metrics["adapters"]))
    with col3:
        st.metric("Synthetic trajectory classes", str(metrics["trajectory_classes"]))
    with col4:
        st.metric(
            "Cough detector AUC (clean test)",
            f"{metrics['auc']:.4f}" if metrics["auc"] is not None else "Unavailable",
        )
    st.caption(
        "Sources: embeddings_metadata.csv; ingestion adapters; trajectory class "
        "definitions; finetune_eval.json (clean_test). The AUC is for binary "
        "cough vs non-cough detection, not disease classification; there is no "
        "held-out disease-classifier metric yet."
    )

    st.markdown(
        "<br><hr style='border-color: var(--prism-border);'><br>",
        unsafe_allow_html=True,
    )

    # ---- System Status ----
    st.markdown(
        "<h3 style='color: var(--prism-text);'>System Status</h3>",
        unsafe_allow_html=True,
    )

    statuses = resource_status()
    for col, (name, (loaded, message)) in zip(
        st.columns(len(statuses)), statuses.items(), strict=True
    ):
        with col:
            st.markdown(f"**{name}**")
            (st.success if loaded else st.warning)(message)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # ---- How It Works ----
    st.markdown(
        "<h3 style='color: var(--prism-text);'>How It Works</h3>",
        unsafe_allow_html=True,
    )
    hw1, hw2, hw3 = st.columns(3)

    with hw1:
        st.markdown(
            """
            <div class="prism-card" style="height: 100%;">
                <h4 style="color: var(--prism-accent);">1. 🎙 Data Ingestion</h4>
                <p style="color: var(--prism-text-muted);">Process raw audio recordings. Detect and isolate individual cough events using our ResNet-18 backbone, extracting deep acoustic embeddings for each event.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hw2:
        st.markdown(
            """
            <div class="prism-card" style="height: 100%;">
                <h4 style="color: var(--prism-accent);">2. 🧠 AI Analysis</h4>
                <p style="color: var(--prism-text-muted);">Explore simulated 30-day patterns with a Transformer trained on synthetic data. Compare audio embeddings with indexed segments and view exploratory disease scores.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hw3:
        st.markdown(
            """
            <div class="prism-card" style="height: 100%;">
                <h4 style="color: var(--prism-accent);">3. 📋 Clinical Report</h4>
                <p style="color: var(--prism-text-muted);">Generate research reports separating audio measurements from simulated trajectory and severity.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.page_link(
            "pages/insights.py",
            label="Open Clinical Insights Workflow",
            icon="➡️",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
