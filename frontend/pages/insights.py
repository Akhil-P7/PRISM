"""
PRISM Frontend — Clinical Insights Dashboard

End-to-end patient cough analysis:
    1. Record or upload audio via microphone / file upload
    2. CNN Cough Detector detects coughs & generates embeddings
    3. Temporal Transformer predicts 30-day trajectory (or demo)
    4. RATM pipeline generates evidence-backed clinical insights

Launch:
    streamlit run frontend/pages/insights.py
"""

from __future__ import annotations

import dataclasses
import datetime
import mimetypes
import os
import random
import string
import sys

# Ensure the project root is on sys.path so that first-party packages
# (retrieval, models, backend, etc.) can be resolved when Streamlit
# launches this page directly.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from frontend.inference import (  # noqa: E402
    audio_to_mel,
    classify_audio,
    classify_disease,
)
from frontend.resources import (  # noqa: E402
    load_cough_detector,
    load_disease_classifier,
    load_ratm_pipeline,
    load_retrieval_encoder,
)
from frontend.styles import inject_css, inject_sidebar_nav  # noqa: E402

st.set_page_config(
    page_title="PRISM - Clinical Insights",
    page_icon="🫁",
    layout="wide",
)

# Inject CSS and sidebar
inject_css()
inject_sidebar_nav("insights")

# ──────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────

TRAJECTORY_INFO = {
    0: ("Stable", "Consistent cough pattern with minimal variation"),
    1: ("Improving", "Cough frequency is decreasing over time"),
    2: ("Increasing", "Cough frequency is rising over time"),
    3: ("Abnormal", "Irregular spike pattern detected"),
}

# ──────────────────────────────────────────────────────────────────
# Cached model loading
# ──────────────────────────────────────────────────────────────────


def generate_patient_id():
    """Generate a random clinical-looking patient ID."""
    prefix = random.choice(["PRISM", "PED", "PULM"])
    nums = "".join(random.choices(string.digits, k=6))
    return f"{prefix}-{nums}"


# ──────────────────────────────────────────────────────────────────
# Page layout
# ──────────────────────────────────────────────────────────────────


def main():
    st.markdown(
        '<h1 class="prism-title">Clinical Insights</h1>', unsafe_allow_html=True
    )
    st.markdown(
        '<p class="prism-subtitle">Acoustic Analysis & Trajectory Prediction</p>',
        unsafe_allow_html=True,
    )

    # Initialize session state for patient ID
    if "patient_id" not in st.session_state:
        st.session_state.patient_id = generate_patient_id()

    # Create layout columns for Patient Info
    info_col1, info_col2, info_col3 = st.columns([2, 1, 1])
    with info_col1:
        patient_name = st.text_input(
            "Patient Name (Optional)", placeholder="e.g. John Doe", key="patient_name"
        )
    with info_col2:
        st.text_input("Patient ID", value=st.session_state.patient_id, disabled=True)
    with info_col3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("New Patient", use_container_width=True):
            st.session_state.patient_id = generate_patient_id()
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Input Tabs ──
    tab_mic, tab_upload, tab_demo = st.tabs(
        ["🎙️ Record Audio", "📁 Upload File", "🧪 Demo Mode"]
    )

    # MODE: Microphone Recording
    with tab_mic:
        st.info("Record a short cough sample directly from your microphone.", icon="🎙️")
        audio_data = st.audio_input("Record your cough", key="mic_input")
        if audio_data is not None:
            _process_audio(
                audio_data.getvalue(),
                st.session_state.patient_id,
                patient_name,
                key_suffix="mic",
            )

    # MODE: File Upload
    with tab_upload:
        uploaded = st.file_uploader(
            "Upload an audio file (WAV, OGG, FLAC, MP3)",
            type=["wav", "ogg", "flac", "mp3", "webm"],
            key="file_upload",
        )
        if uploaded is not None:
            st.audio(
                uploaded,
                format=uploaded.type
                or mimetypes.guess_type(uploaded.name)[0]
                or "application/octet-stream",
            )
            _process_audio(
                uploaded.getvalue(),
                st.session_state.patient_id,
                patient_name,
                key_suffix="upload",
            )

    # MODE: Demo Mode
    with tab_demo:
        st.info(
            "Demo mode generates a synthetic 30-day patient record and runs the full RATM pipeline.",
            icon="🧪",
        )

        demo_trajectory = st.selectbox(
            "Simulated 30-day context (selected class)",
            options=[0, 1, 2, 3],
            format_func=lambda x: f"{TRAJECTORY_INFO[x][0]} - {TRAJECTORY_INFO[x][1]}",
            index=2,
        )

        if st.button("Generate Demo Insight", type="primary", use_container_width=True):
            with st.spinner("Running RATM pipeline on synthetic data..."):
                try:
                    pipeline = load_ratm_pipeline()
                    insight = pipeline.generate_demo_insight(
                        trajectory_class=demo_trajectory,
                        subject_id=st.session_state.patient_id,
                    )
                    _render_clinical_report(
                        dataclasses.asdict(insight), patient_name=patient_name
                    )
                except Exception as e:
                    st.error(f"Pipeline error: {e}")


def _process_audio(
    audio_bytes: bytes, patient_id: str, patient_name: str, key_suffix: str = "audio"
):
    """Process audio: detect cough, show results, generate insight."""

    with st.spinner("Processing audio through CNN cough detector..."):
        try:
            mel_spec, waveform, sr = audio_to_mel(audio_bytes)
            model, device = load_cough_detector()
            try:
                retrieval_model = load_retrieval_encoder()
            except Exception as exc:
                retrieval_model = None
                st.warning(f"Retrieval encoder unavailable, retrieval skipped: {exc}")
            result = classify_audio(
                mel_spec,
                model,
                device,
                waveform=waveform,
                sr=sr,
                retrieval_model=retrieval_model,
            )
        except Exception as e:
            st.error(f"Audio processing error: {e}")
            return

    # Phase B: Audio Detection Results
    st.divider()
    st.markdown("#### From your audio: cough detection")

    duration = len(waveform) / sr

    col_det1, col_det2, col_det3 = st.columns(3)
    with col_det1:
        if result["is_cough"]:
            st.success("Cough Detected", icon="✅")
        else:
            st.warning("No Cough Detected", icon="❌")
    with col_det2:
        st.metric("Cough probability", f"{result['probability']:.1%}")
    with col_det3:
        st.metric(
            "Audio Duration", f"{duration:.1f}s  ({result['num_segments']} segments)"
        )

    # Segment probability bars
    seg_probs = result.get("segment_probs", [])
    if len(seg_probs) > 1:
        with st.expander(
            f"Per-Segment Analysis ({len(seg_probs)} segments)", expanded=True
        ):
            for i, prob in enumerate(seg_probs):
                color = "var(--severity-high)" if prob > 0.5 else "var(--prism-accent)"
                label = "cough" if prob > 0.5 else "non-cough"
                st.markdown(
                    f"""
                    <div class="prism-prob-row">
                        <div class="prism-prob-label" style="flex: 0 0 70px;">Seg {i+1}</div>
                        <div class="prism-prob-bar-container">
                            <div class="prism-prob-bar"
                                 style="width: {prob*100}%; background-color: {color};"></div>
                        </div>
                        <div class="prism-prob-val">{prob:.0%}</div>
                        <div style="flex: 0 0 90px; text-align: right; font-size: 0.8rem;
                                    color: var(--prism-text-dim);">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Phase C: Clinical Insight Generation
    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        "Trajectory analysis requires 30 days of data. "
        "The selected class generates a simulated history independent of your audio. "
        "The Temporal Transformer was trained only on synthetic data.",
        icon="📅",
    )

    traj_class = st.selectbox(
        "Simulated 30-day context (selected class)",
        options=[0, 1, 2, 3],
        format_func=lambda x: f"{TRAJECTORY_INFO[x][0]} - {TRAJECTORY_INFO[x][1]}",
        index=0,
        key=f"traj_select_{key_suffix}",
    )

    if st.button(
        "Generate Clinical Report",
        type="primary",
        use_container_width=True,
        key=f"gen_report_{key_suffix}",
    ):
        with st.spinner("Running RATM pipeline..."):
            try:
                pipeline = load_ratm_pipeline()
                from retrieval.ratm_pipeline import generate_simulated_stats

                insight = pipeline.generate_insight(
                    patient_stats=generate_simulated_stats(traj_class, patient_id),
                    # Index space: encode() of cough_detector_best.pt.
                    patient_embedding=result["retrieval_embedding"],
                    subject_id=patient_id,
                    trajectory_source="simulated",
                )
                insight_dict = dataclasses.asdict(insight)
                insight_dict["audio_analysis"] = {
                    key: result[key]
                    for key in ("probability", "num_segments", "segment_probs")
                }

                # Predict disease probabilities using the cached classifier
                try:
                    classifier = load_disease_classifier()
                    insight_dict["disease_probabilities"] = classify_disease(
                        result["backbone_embedding"], classifier
                    )
                except Exception as e:
                    st.warning(f"Could not load disease classifier: {e}")

                _render_clinical_report(insight_dict, patient_name=patient_name)
            except Exception as e:
                st.error(f"Pipeline error: {e}")


def _render_clinical_report(insight: dict, patient_name: str = ""):
    """Render the formal PRISM Clinical Report Card using native Streamlit widgets."""

    st.divider()

    patient_display = (
        f"{patient_name} ({insight['patient_id']})"
        if patient_name
        else insight["patient_id"]
    )
    timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")

    traj_name = str(insight["trajectory_class"])
    severity = insight["overall_severity"]

    # ── Report Header ──
    st.markdown(
        f"""
        <div style="background-color: rgba(0, 180, 216, 0.05);
                    border: 1px solid var(--prism-border);
                    border-radius: 8px; padding: 1.2rem; margin-bottom: 1.5rem;">
            <h3 style="margin: 0 0 0.5rem 0; color: var(--prism-text);
                       font-weight: 700; letter-spacing: 0.5px;">
                PRISM CLINICAL ASSESSMENT REPORT
            </h3>
            <div style="display: flex; justify-content: space-between;
                        color: var(--prism-text-muted);
                        font-family: 'JetBrains Mono', monospace; font-size: 0.9rem;">
                <span>Patient: <strong style="color: var(--prism-text);">{patient_display}</strong></span>
                <span>Generated: {timestamp}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Key Metrics ──
    simulated = insight.get("trajectory_source") == "simulated"
    observations = insight.get("observations", [])
    evidence_observations = [
        o for o in observations if o["category"] == "similar_cases"
    ]
    if simulated:
        # Keep audio-derived evidence out of the simulated-context section below.
        observations = [o for o in observations if o["category"] != "similar_cases"]

    st.markdown("#### From your audio: acoustic retrieval evidence")
    st.write(f"Evidence source: **{insight['evidence_source']}**")
    st.caption(insight.get("evidence_note", ""))
    if insight["evidence_source"] == "turbovec":
        st.dataframe(
            [
                {
                    "Subject ID": case["subject_id"],
                    "Approximate similarity": case["similarity_score"],
                }
                for case in insight.get("similar_cases", [])
            ],
            hide_index=True,
        )
        st.caption(
            "Approximate cosine similarity from a 4-bit compressed index, capped at "
            "1.0. Not calibrated and not a probability. The compressed index often "
            "misses exact nearest neighbours: on 200 stored segments it returned "
            "the segment itself first 52% of the time, against 99% for exact "
            "search (evaluation/retrieval_geometry.json)."
        )
    elif insight["evidence_source"] == "illustrative":
        st.warning("Illustrative examples only; no retrieved evidence for this audio.")
    if simulated:
        for obs in evidence_observations:
            st.markdown(obs["text"])

    # ── Disease Probabilities ──
    probs = insight.get("disease_probabilities")
    if probs:
        st.markdown("#### From your audio: exploratory disease probabilities")
        st.caption(
            "Based on normalized CNN GAP features. This checkpoint has no held-out disease evaluation; scores are exploratory."
        )

        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

        for disease, prob in sorted_probs:
            color = "var(--prism-accent)"
            if prob > 0.5:
                color = "var(--severity-high)"
            elif prob > 0.3:
                color = "var(--severity-moderate)"

            st.markdown(
                f"""
                <div class="prism-prob-row">
                    <div class="prism-prob-label">{disease}</div>
                    <div class="prism-prob-bar-container">
                        <div class="prism-prob-bar"
                             style="width: {prob*100}%; background-color: {color};"></div>
                    </div>
                    <div class="prism-prob-val">{prob:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        "### Simulated 30-day context (selected class)"
        if insight.get("trajectory_source") == "simulated"
        else "### Provided longitudinal context"
    )
    st.caption(
        "Temporal Transformer trained only on synthetic data. Its confidence and severity describe this context, not the uploaded audio."
    )
    col_t, col_c, col_s = st.columns(3)
    with col_t:
        st.metric("Context trajectory", traj_name.upper())
    with col_c:
        st.metric("Context model confidence", f"{insight['trajectory_confidence']:.0%}")
    with col_s:
        st.metric("Context severity", severity.upper())

    # ── Clinical Summary ──
    st.markdown("#### Context summary")
    st.markdown(
        f"""
        <div style="background-color: var(--prism-bg);
                    border-left: 4px solid var(--prism-accent);
                    padding: 1.2rem; border-radius: 4px; line-height: 1.6;">
            {insight["summary"]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    # ── Observations ──
    if observations:
        st.markdown("#### Context observations")
        for i, obs in enumerate(observations):
            sev = obs["severity"]
            cat = obs["category"].replace("_", " ").title()
            expanded = i == 0 or sev in ("high", "moderate")
            with st.expander(f"{sev.upper()}  ·  {cat}", expanded=expanded):
                st.markdown(obs["text"])

    st.divider()

    # ── Download Report ──
    import json

    report_json = json.dumps(insight, indent=2)
    st.download_button(
        label="⬇ Download Report (JSON)",
        data=report_json,
        file_name=f"prism_report_{insight['patient_id']}.json",
        mime="application/json",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
