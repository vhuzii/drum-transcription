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
    bpm = st.number_input("BPM", min_value=40.0, max_value=240.0, value=120.0, step=1.0)
    checkpoint = st.text_input("Checkpoint path", value="checkpoints/best_model.pt")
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

    with st.spinner("Transcribing…"):
        result = transcribe_audio_to_midi(
            audio_path,
            ckpt,
            bpm=float(bpm),
            midi_path=midi_path,
            events_path=events_path,
        )

    st.success(f"Found {len(result.quantized_events)} quantized events")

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
            float(bpm),
            duration_seconds=duration,
            class_names=MVP_DRUM_CLASSES,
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
    st.info("Upload a WAV, set BPM and checkpoint, then press Transcribe.")
