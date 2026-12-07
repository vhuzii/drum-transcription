"""Streamlit UI for drum transcription.

Run:
    streamlit run app/streamlit_app.py

This UI only calls ``transcription_service`` — no model internals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from drum_transcription.audio.features import compute_log_mel
from drum_transcription.audio.loading import load_audio
from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.labels import events_to_multihot
from drum_transcription.services.transcription_service import transcribe_audio_to_midi
from drum_transcription.visualization.plots import grid_matrix_figure

st.set_page_config(page_title="Drum Transcription", layout="wide")
st.title("Automatic Drum Transcription")
st.caption("WAV → multi-label onsets → 1/16 grid → MIDI")

with st.sidebar:
    st.header("Settings")
    auto_bpm = st.checkbox(
        "Auto-detect BPM and grid offset",
        value=True,
        help="Estimate tempo and beat phase from the audio. Untick to enter BPM manually.",
    )
    bpm = st.number_input(
        "BPM",
        min_value=40.0,
        max_value=240.0,
        value=120.0,
        step=1.0,
        disabled=auto_bpm,
    )
    checkpoint = st.text_input("Checkpoint path", value="checkpoints/best_model.pt")
    with st.expander("Class thresholds", expanded=False):
        st.caption(
            "Override onset thresholds from the checkpoint. "
            "Higher = fewer notes for that class."
        )
        override_thresholds = st.checkbox("Override thresholds", value=False)
        thr_kick = st.slider("kick", 0.0, 1.0, 0.8, 0.05, disabled=not override_thresholds)
        thr_snare = st.slider("snare", 0.0, 1.0, 0.9, 0.05, disabled=not override_thresholds)
        thr_hh = st.slider(
            "hihat_closed", 0.0, 1.0, 0.9, 0.05, disabled=not override_thresholds
        )
    regularize_pulse = st.checkbox(
        "Regularize hi-hat pulse",
        value=True,
        help="Snap closed hi-hat hits that are near a steady pulse onto it.",
    )
    pulse_period_label = st.selectbox(
        "Hi-hat pulse",
        ("auto", "eighths (1/8)", "quarters (1/4)"),
        index=0,
        disabled=not regularize_pulse,
    )
    pulse_fill = st.slider(
        "Hi-hat gap fill (max missing pulse hits)",
        0,
        4,
        1,
        disabled=not regularize_pulse,
        help="Only used for quarter-note or slower pulses. 0 = never invent notes.",
    )
    uploaded = st.file_uploader("Upload WAV", type=["wav"])
    run = st.button("Transcribe", type="primary")

if run:
    if uploaded is None:
        st.error("Upload a WAV file first.")
        st.stop()
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        st.error(f"Checkpoint not found: {ckpt}")
        st.stop()

    tmp_dir = Path("outputs/streamlit")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    audio_path = tmp_dir / "input.wav"
    audio_path.write_bytes(uploaded.getvalue())
    midi_path = tmp_dir / "output.mid"
    events_path = tmp_dir / "events.json"
    thresholds = (
        {
            "kick": float(thr_kick),
            "snare": float(thr_snare),
            "hihat_closed": float(thr_hh),
        }
        if override_thresholds
        else None
    )

    with st.spinner("Transcribing…"):
        period_map = {"auto": None, "eighths (1/8)": 2, "quarters (1/4)": 4}
        result = transcribe_audio_to_midi(
            audio_path,
            ckpt,
            bpm=None if auto_bpm else float(bpm),
            midi_path=midi_path,
            events_path=events_path,
            thresholds=thresholds,
            regularize_pulse=regularize_pulse,
            pulse_fill_max_gaps=int(pulse_fill),
            pulse_period_sixteenths=period_map[pulse_period_label],
        )

    st.success(f"Found {len(result.quantized_events)} quantized events")
    if result.tempo is not None and auto_bpm:
        if result.tempo.reliable:
            st.info(
                f"Detected tempo: **{result.bpm:.1f} BPM**, grid offset "
                f"{result.grid_offset * 1000:.0f} ms "
                f"(confidence {result.tempo.confidence:.2f})"
            )
        else:
            st.warning(
                f"Tempo detection was unreliable; fell back to {result.bpm:.0f} BPM. "
                "Untick auto-detect and enter the BPM manually."
            )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original audio")
        st.audio(audio_path.read_bytes(), format="audio/wav")
        waveform, sr = load_audio(audio_path)
        mel = compute_log_mel(waveform, sample_rate=sr)
        st.subheader("Log-mel spectrogram")
        st.image(np.flipud(mel.numpy()), caption="log-mel", use_container_width=True)

    with col2:
        st.subheader("1/16 drum grid")
        duration = max((e.timestamp for e in result.quantized_events), default=0.0) + 0.5
        grid = events_to_multihot(
            list(result.raw_events),
            result.bpm,
            duration_seconds=duration,
            class_names=MVP_DRUM_CLASSES,
            offset=result.grid_offset,
        )
        fig = grid_matrix_figure(grid, MVP_DRUM_CLASSES, title="Predicted 1/16 grid")
        st.pyplot(fig)

    st.subheader("Events")
    rows = [
        {
            "instrument": e.instrument,
            "raw_s": round(e.raw_timestamp, 4),
            "quantized_s": round(e.timestamp, 4),
            "grid_index": e.grid_index,
        }
        for e in result.quantized_events
    ]
    st.dataframe(rows, use_container_width=True)

    st.download_button(
        "Download MIDI",
        data=midi_path.read_bytes(),
        file_name="transcription.mid",
        mime="audio/midi",
    )
    if events_path.is_file():
        st.download_button(
            "Download events JSON",
            data=events_path.read_bytes(),
            file_name="events.json",
            mime="application/json",
        )
else:
    st.info("Upload a WAV, choose auto or manual BPM and a checkpoint, then press Transcribe.")
