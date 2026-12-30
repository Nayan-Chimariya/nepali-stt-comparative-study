"""Turn a Nepali audio file into text with both trained models. Run from the project folder:

uv run streamlit run notebook_bikin/app.py
"""
import time

import streamlit as st

from speech_models import SR, ConformerTranscriber, WhisperTranscriber, load_audio, split_audio

st.set_page_config(page_title="Nepali speech to text", layout="wide")


@st.cache_resource(show_spinner="Loading the models (only the first time)...")
def load_models():
    return {"Whisper-small (fine-tuned)": WhisperTranscriber(), "Conformer (from scratch)": ConformerTranscriber()}


st.title("Nepali speech to text")
st.write("Upload a recording and compare what the two trained models write.")
file = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg"])
if file is None:
    st.stop()
st.audio(file, format=file.type)  # without the type, the player expects WAV
if not st.button("Transcribe", type="primary"):
    st.stop()

try:
    audio = load_audio(file)
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception:  # the audio library raises different errors for damaged files
    st.error("This file could not be read as audio. Try saving it as WAV or MP3.")
    st.stop()

parts = split_audio(audio)
st.caption(f"{len(audio) / SR:.1f} seconds of audio after cutting silence at the ends"
           + (f", processed in {len(parts)} parts" if len(parts) > 1 else ""))
models = load_models()
for column, (name, model) in zip(st.columns(2), models.items()):
    with column:
        st.subheader(name)
        progress = st.progress(0.0, "Listening...")
        start, texts = time.time(), []
        for i, part in enumerate(parts, 1):
            texts.append(model(part))
            progress.progress(i / len(parts), f"Part {i} of {len(parts)}")
        progress.empty()
        text = " ".join(t for t in texts if t)
        if text:
            st.code(text, language=None, wrap_lines=True)  # has a copy button
        else:
            st.warning("No speech was recognised.")
        st.caption(f"{time.time() - start:.1f} seconds")
