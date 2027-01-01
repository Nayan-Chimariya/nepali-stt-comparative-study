"""Nepali speech to text: try every trained model, and compare their scores. Run from the project folder:

uv run streamlit run streamlit/app.py

This folder must not get an __init__.py: Python would then import it instead of the streamlit package.
"""
import difflib
import html
import re
import sys
import time
from pathlib import Path

import altair as alt
import jiwer
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "src"), str(ROOT / "notebooks")]
from nayan_models import CTCTranscriber, WhisperAdapterTranscriber  # noqa: E402
from prep import clean_text, trim  # noqa: E402
from speech_models import SR, ConformerTranscriber, WhisperTranscriber, cut_silence, load_audio, split_audio  # noqa: E402

# name in the app: (how to load it, about, name in reports/shared_comparison.csv). Best score first.
MODELS = {
    "Whisper-small, full fine-tuning": (WhisperTranscriber, "Bikin", "Whisper-small, full"),
    "wav2vec 2.0, full fine-tuning": (lambda **lm: CTCTranscriber("ft-clean", **lm), "Nayan, 85 h", "wav2vec 2.0, full, 85 h"),
    "Conformer from scratch (Nayan)": (lambda **lm: CTCTranscriber("v2", **lm), "Nayan, 85 h", "Section 2 Conformer"),
    "Conformer from scratch (Bikin)": (ConformerTranscriber, "Bikin", "Conformer"),
    "Whisper-medium + QLoRA": (lambda: WhisperAdapterTranscriber("whisper-medium-qlora"), "Nayan, 15 h", "Whisper-medium + QLoRA"),
    "Whisper-medium + LoRA": (lambda: WhisperAdapterTranscriber("whisper-medium-lora"), "Nayan, 15 h", "Whisper-medium + LoRA"),
    "Whisper-small + LoRA": (lambda: WhisperAdapterTranscriber("whisper-small-lora"), "Nayan, 15 h", "Whisper-small + LoRA"),
    "CNN + BiGRU from scratch": (lambda **lm: CTCTranscriber("v1", **lm), "Nayan, 85 h", "CNN+GRU"),
}
BIKIN = {"Whisper-small, full fine-tuning", "Conformer from scratch (Bikin)"}
CAN_USE_LM = {"wav2vec 2.0, full fine-tuning", "Conformer from scratch (Nayan)", "CNN + BiGRU from scratch"}


@st.cache_resource(show_spinner="Loading the model (only the first time)...")
def load_model(name, lm):
    return MODELS[name][0](**({"lm": True} if lm else {}))


def transcribe(name, lm, audio):
    """Each pipeline cuts silence and splits long audio in its own way, exactly as when its scores were measured."""
    model = load_model(name, lm)
    if name in BIKIN:
        return " ".join(t for t in map(model, split_audio(cut_silence(audio))) if t)
    return model(trim(audio))


# ---------- Test clips ----------

@st.cache_data(show_spinner="Reading the list of test clips...")
def test_clips():
    """Clips that are in the test sets of both pipelines, so that no model here was trained on them."""
    raw = pd.read_csv(ROOT / "data/bikin/raw_data.csv", dtype={"clip_id": str, "speaker_id": str}, encoding="utf-8-sig")
    sets = {}
    for label, source, part in (("SLR54 (short phrases)", "slr54", "test"), ("FLEURS (full sentences)", "fleurs", "fleurs")):
        d = pd.read_parquet(ROOT / f"reports/predictions/v1__{part}.parquet")
        d = d.assign(clip_id=d.utterance_id.str.removesuffix(".wav"))
        if part == "test":
            other = pd.read_csv(ROOT / "models/bikin/whisper-small/slr54_test_predictions.csv", dtype=str, encoding="utf-8-sig")
            d = d[d.clip_id.isin(other.clip_id)]
        sets[label] = d[["clip_id", "text"]].merge(raw.loc[raw.source == source, ["clip_id", "audio_file", "offset", "samples"]], on="clip_id")
    return sets


def read_clip(clip):
    sound = np.memmap(ROOT / "data/bikin/audio" / clip.audio_file, "<i2", "r")
    return sound[clip.offset: clip.offset + clip.samples].astype(np.float32) / 32768


# ---------- Marking mistakes ----------

def letters(s):
    """Split into written letters, so vowel signs and conjuncts stay attached to their consonant."""
    return re.findall(r"(?:[\u0915-\u0939\u0958-\u095F]\u094D)*[^\u0900-\u0903\u093A-\u094F][\u0900-\u0903\u093A-\u094F]*|.", s)


def marked(ref, hyp):
    """The transcript as HTML, with wrong or extra letters underlined in red and missing ones struck through."""
    out, ref, hyp = [], letters(ref), letters(hyp)
    for op, a, b, c, d in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        missing, written = html.escape("".join(ref[a:b])), html.escape("".join(hyp[c:d]))
        if op == "equal":
            out.append(written)
            continue
        if missing:
            out.append(f"<del style='opacity:.5'>{missing}</del>")
        if written:
            out.append(f"<span style='background:#d6453d33;border-bottom:2px solid #d6453d'>{written}</span>")
    return "".join(out)


# ---------- Pages ----------

def choose_audio():
    """Returns the audio and its correct text, if known."""
    source = st.segmented_control("Speech from", ["Upload", "Microphone", "Test clip"], default="Upload", required=True)
    if source == "Test clip":
        sets = test_clips()
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        chosen = left.selectbox("Test set", list(sets), help="Neither pipeline trained on these clips.")
        if right.button("Another clip", width="stretch") or st.session_state.get("clip_set") != chosen:
            st.session_state.clip_set, st.session_state.clip = chosen, sets[chosen].sample(1).iloc[0]
        clip = st.session_state.clip
        audio = read_clip(clip)
        st.audio(audio, sample_rate=SR)
        return audio, clip.text
    if source == "Upload":
        file = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg"])
        if file:
            st.audio(file, format=file.type)  # without the type, the player expects WAV
    else:
        file = st.audio_input("Record", sample_rate=SR)
    if file is None:
        return None, ""
    try:
        return load_audio(file), ""
    except ValueError as e:
        st.error(str(e))
    except Exception:  # the audio library raises different errors for damaged files
        st.error("This file could not be read as audio. Try saving it as WAV or MP3.")
    return None, ""


def inference_page():
    st.title("Nepali speech to text")
    audio, known = choose_audio()
    reference = st.text_area("Correct text (optional, to measure mistakes)", known, height=80)
    names = st.multiselect("Models", list(MODELS), default=list(MODELS)[:2],
                           help="wav2vec 2.0 and the LoRA models download their base model the first time (up to 3 GB).")
    if "Whisper-medium + QLoRA" in names:
        st.caption("QLoRA was trained on a 4-bit base model but runs here on the full-precision one, so its text can differ slightly from its scored text.")
    lm = st.toggle("Use the language model", disabled=not CAN_USE_LM & set(names),
                   help="Helps wav2vec 2.0 and Nayan's scratch models choose likely words. The other models do not use it.")
    if not st.button("Transcribe", type="primary", disabled=audio is None or not names):
        return
    ref = clean_text(reference)
    st.caption(f"{len(audio) / SR:.1f} seconds of audio."
               + (" Underlined red is wrong or extra, struck through is missing." if ref else ""))
    for start in range(0, len(names), 2):
        for column, name in zip(st.columns(2), names[start: start + 2]):
            with column.container(border=True):
                use_lm = lm and name in CAN_USE_LM
                st.markdown(f"**{name}{' + language model' if use_lm else ''}**")
                try:
                    with st.spinner("Listening..."):
                        load_model(name, use_lm)  # so that the time below is transcription only
                        began = time.time()
                        text = transcribe(name, use_lm, audio)
                except OSError as e:  # missing model file, or no internet for a base model
                    st.error(f"This model could not be loaded. {e}")
                    continue
                note = f"{MODELS[name][1]} · {time.time() - began:.1f} s"
                if ref:
                    note = f"WER {100 * jiwer.wer(ref, text):.0f}% · CER {100 * jiwer.cer(ref, text):.0f}% · {note}"
                    st.markdown(f"<p style='font-size:1.3em;line-height:1.9'>{marked(ref, text)}</p>", unsafe_allow_html=True)
                if text:
                    st.code(text, language=None, wrap_lines=True)  # has a copy button
                else:
                    st.warning("No speech was recognised.")
                st.caption(note)


def comparison_page():
    st.title("Model comparison")
    st.write("Every model is scored on the same clips, and none of them was trained on these clips.")
    scores = pd.read_csv(ROOT / "reports/shared_comparison.csv")
    scores["model"] = scores.model.replace({csv: name for name, (_, _, csv) in MODELS.items()})
    left, right = st.columns(2)
    chosen = left.selectbox("Test set", scores.set.unique())
    metric = right.selectbox("Measure", ["WER", "CER", "clips fully correct %"],
                             help="WER is the share of wrong words, CER the share of wrong characters.")
    untouched = st.toggle("Show Whisper before fine-tuning")
    d = scores[(scores.set == chosen) & (untouched | ~scores.model.str.contains("untouched"))]
    higher = metric == "clips fully correct %"
    d = d.sort_values(metric, ascending=not higher)

    st.caption(f"{d.clips.iloc[0]:,} clips. {'Higher' if higher else 'Lower'} is better."
               + (" Thin lines are 95% confidence intervals: small differences may be chance." if metric == "WER" else ""))
    dark = st.context.theme.type == "dark"
    blue, ink = ("#338ced", "#efefef") if dark else ("#257de0", "#191919")
    base = alt.Chart(d.rename(columns={metric: "value"})).encode(
        y=alt.Y("model:N", sort=d.model.tolist(), title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("value:Q", title=metric, format=".1f")])
    room = d.high.max() if metric == "WER" else d[metric].max()
    x = alt.X("value:Q", title=metric if higher else f"{metric} %", scale=alt.Scale(domain=[0, room * 1.1]))
    chart = base.mark_bar(color=blue, cornerRadiusEnd=4, size=18).encode(x=x)
    if metric == "WER":
        chart += base.mark_rule(strokeWidth=2, color=ink).encode(x="low:Q", x2="high:Q")
    end = "high:Q" if metric == "WER" else "value:Q"
    chart += base.mark_text(align="left", dx=6, color=ink).encode(x=end, text=alt.Text("value:Q", format=".1f"))
    st.altair_chart(chart.properties(height=34 * len(d) + 40), width="stretch")
    st.dataframe(d.drop(columns=["set", "clips"]), hide_index=True, width="stretch",
                 column_config={"low": "WER, low", "high": "WER, high"} | {
                     c: st.column_config.NumberColumn(format="%.1f") for c in d.columns if c not in ("set", "model", "clips", "low", "high")})
    st.caption("The wav2vec 2.0 models with 15 h of training and with LoRA appear only here: their model files are not in this project.")

    st.subheader("Effect of the language model")
    st.write("WER on all 726 FLEURS test clips, with the settings the inference page uses.")
    lm = pd.read_csv(ROOT / "reports/results_lm.csv")
    lm = lm[(lm.set == "fleurs") & (lm["weights from"] == "fleursdev")].set_index("model")
    names = {"Fine-tuned, clean rerun": "wav2vec 2.0, full fine-tuning", "Scratch v2": "Conformer from scratch (Nayan)",
             "Scratch v1": "CNN + BiGRU from scratch"}
    st.dataframe(lm.loc[list(names), ["WER without", "WER with"]].rename(index=names).round(1), width="stretch")


st.set_page_config(page_title="Nepali speech to text", layout="wide")
st.navigation([st.Page(inference_page, title="Transcribe", icon=":material/mic:"),
               st.Page(comparison_page, title="Compare models", icon=":material/bar_chart:")]).run()
