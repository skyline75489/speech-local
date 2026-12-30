"""ASR, VAD, and speaker diarization for speech-local (sherpa-onnx)."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

MODEL_DIR = Path(os.environ.get("ASR_MODEL_DIR", "~/.cache/speech-local/models")).expanduser()
ASR_DIR = MODEL_DIR / "asr" / "paraformer"
SV_DIR = MODEL_DIR / "asr" / "sensevoice"
FIRERED_DIR = MODEL_DIR / "asr" / "firered"
PUNCT_DIR = MODEL_DIR / "punctuation"
VAD_MODEL = MODEL_DIR / "vad" / "silero_vad.onnx"
DIAR_SEG_MODEL = MODEL_DIR / "diarization" / "model.onnx"
DIAR_EMB_MODEL = (
    MODEL_DIR / "diarization" / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)

SAMPLE_RATE = 16000
NUM_THREADS = int(os.environ.get("ASR_NUM_THREADS", "0")) or (os.cpu_count() or 4)

# Which recognizer to run.
#   sensevoice - SenseVoice-Small; per-chunk decode, punctuation + ITN, and
#                language/emotion tags. Tuned on short utterances: fed a whole
#                recording it silently truncates, so it must be VAD-chunked.
#   paraformer - paraformer-zh; no punctuation, but one-shot on long audio.
#   firered   - FireRedASR2-AED (zh/en, int8); much stronger than SenseVoice
#                but larger (~1.2 GB RAM) and slower on CPU. No language code
#                or punctuation tokens; also decoded per VAD chunk.
ASR_ENGINE = os.environ.get("ASR_ENGINE", "sensevoice").strip().lower()
ASR_LANGUAGE = os.environ.get("ASR_LANGUAGE", "auto").strip() or "auto"
ASR_USE_ITN = os.environ.get("ASR_USE_ITN", "1").strip().lower() not in ("0", "false", "no", "off")

# SenseVoice language codes. "auto" runs its language-ID head per chunk, which
# on short Mandarin VAD chunks often guesses Japanese (the languages share
# kanji); an explicit code skips LID and decodes with that language's tokens.
SENSEVOICE_LANGS = frozenset({"auto", "zh", "en", "yue", "ja", "ko", "nospeech"})
_LANG_ALIASES = {"cmn": "zh", "zho": "zh", "jpn": "ja", "kor": "ko", "eng": "en"}


def normalize_language(value: str | None) -> str:
    """Map a BCP-47 locale (zh-CN, ja-JP, ...) to a SenseVoice language code."""
    raw = (value or "").strip().lower().replace("_", "-")
    if not raw:
        return ASR_LANGUAGE
    base = raw.split("-")[0]
    base = _LANG_ALIASES.get(base, base)
    if base in SENSEVOICE_LANGS:
        return base
    return ASR_LANGUAGE

# The pyannote segmenter slides a window over the audio; this is the step
# between two windows. 0.1 means 10x overlap - precise, but the segmenter is
# the dominant cost in the pipeline (measured on a 120 s clip: ASR rtf 0.05,
# diarization rtf 0.35 at 0.1). 0.25 finds the same speaker segments at
# ~2.4x less compute; 0.5 is ~4.8x less but starts to merge short turns.
DIARIZATION_SHIFT = float(os.environ.get("ASR_DIARIZATION_SHIFT", "0.25"))


def log(msg: str) -> None:
    print(f"[speech] {msg}", flush=True)


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None


@dataclass
class AsrState:
    recognizer: Any
    vad_config: Any
    diarizer: Any | None
    asr_name: str
    engine: str = "paraformer"
    recognizer_lang: str = ASR_LANGUAGE
    punctuator: Any | None = None
    recognizer_cache: dict[str, Any] = field(default_factory=dict)
    diarizer_cache: dict[int, Any] = field(default_factory=dict)

    def recognizer_for(self, language: str | None) -> Any:
        """Recognizer for a requested language, loaded on first use."""
        lang = normalize_language(language)
        if self.engine != "sensevoice" or lang == self.recognizer_lang:
            return self.recognizer
        cached = self.recognizer_cache.get(lang)
        if cached is None:
            log(f"loading SenseVoice recognizer for language={lang}")
            cached = _build_sensevoice(lang)
            self.recognizer_cache[lang] = cached
        return cached

    def decode_chunk(self, chunk: np.ndarray, recognizer: Any | None = None) -> str:
        """Decode one VAD chunk; returns the text (empty if nothing heard)."""
        recognizer = recognizer or self.recognizer
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, chunk)
        recognizer.decode_stream(stream)
        result = stream.result
        text = (result.text or "").strip()
        if self.engine == "sensevoice":
            # SenseVoice prefixes the transcript with <|zh|><|HAPPY|><|Speech|>
            # style tags; whitespace and the tags are noise for the script.
            text = _strip_sensevoice_tags(text)
        elif self.punctuator is not None and text:
            # FireRed/paraformer tokens carry no punctuation.
            text = self.punctuator.add_punctuation(text)
        return text.strip()


def _strip_sensevoice_tags(text: str) -> str:
    import re

    return re.sub(r"<\|[^|]*\|>", "", text).strip()


def _first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def _build_sensevoice(language: str) -> Any:
    model = _first_existing(SV_DIR / "model.int8.onnx", SV_DIR / "model.onnx")
    tokens = SV_DIR / "tokens.txt"
    if model is None or not tokens.is_file():
        raise RuntimeError(f"SenseVoice model files missing in {SV_DIR}")
    log(
        f"loading SenseVoice {model.name} ({model.stat().st_size / 1e6:.0f} MB, "
        f"language={language}, itn={ASR_USE_ITN})"
    )
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model),
        tokens=str(tokens),
        num_threads=NUM_THREADS,
        feature_dim=80,
        sample_rate=SAMPLE_RATE,
        decoding_method="greedy_search",
        language=language,
        use_itn=ASR_USE_ITN,
        provider="cpu",
    )


def _build_firered() -> Any:
    encoder = _first_existing(FIRERED_DIR / "encoder.int8.onnx", FIRERED_DIR / "encoder.onnx")
    decoder = _first_existing(FIRERED_DIR / "decoder.int8.onnx", FIRERED_DIR / "decoder.onnx")
    tokens = FIRERED_DIR / "tokens.txt"
    if encoder is None or decoder is None or not tokens.is_file():
        raise RuntimeError(
            f"FireRedASR model files missing in {FIRERED_DIR} "
            "(expected encoder.int8.onnx, decoder.int8.onnx, tokens.txt); "
            "run tools/fetch_asr_models.sh --firered"
        )
    log(
        f"loading ASR: FireRedASR2 {encoder.name} + {decoder.name} "
        f"({(encoder.stat().st_size + decoder.stat().st_size) / 1e6:.0f} MB)"
    )
    return sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
        encoder=str(encoder),
        decoder=str(decoder),
        tokens=str(tokens),
        num_threads=NUM_THREADS,
        decoding_method="greedy_search",
        provider="cpu",
    )


def _build_recognizer() -> tuple[Any, str, str]:
    """Load the configured recognizer; returns (recognizer, name, engine)."""
    if ASR_ENGINE == "firered":
        return _build_firered(), "fire-red-asr2-zh_en", "firered"

    if ASR_ENGINE == "sensevoice":
        model = _first_existing(SV_DIR / "model.int8.onnx", SV_DIR / "model.onnx")
        tokens = SV_DIR / "tokens.txt"
        if model is not None and tokens.is_file():
            recognizer = _build_sensevoice(ASR_LANGUAGE)
            return recognizer, f"sensevoice-small-{ASR_LANGUAGE}", "sensevoice"
        log(f"WARNING: SenseVoice model missing in {SV_DIR}; falling back to paraformer")

    if not ASR_DIR.is_dir():
        raise RuntimeError(
            f"ASR model directory not found: {ASR_DIR}\n"
            "Run tools/fetch_asr_models.sh to download the models."
        )
    model = _first_existing(ASR_DIR / "model.int8.onnx", ASR_DIR / "model.onnx")
    tokens = ASR_DIR / "tokens.txt"
    if model is None or not tokens.is_file():
        raise RuntimeError(
            f"ASR model files missing in {ASR_DIR} "
            "(expected model.int8.onnx/model.onnx and tokens.txt)"
        )
    log(f"loading ASR: {model.name} ({model.stat().st_size / 1e6:.0f} MB)")
    recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(model),
        tokens=str(tokens),
        num_threads=NUM_THREADS,
        feature_dim=80,
        sample_rate=SAMPLE_RATE,
        decoding_method="greedy_search",
        provider="cpu",
    )
    return recognizer, "paraformer-zh", "paraformer"


def _build_diarizer(num_speakers: int) -> Any:
    """Build a diarizer; -1 means 'let the clustering decide'."""
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(DIAR_SEG_MODEL), window_shift_ratio=DIARIZATION_SHIFT
            ),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(DIAR_EMB_MODEL), num_threads=NUM_THREADS
        ),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("diarization config is invalid; check the model files")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def load_asr() -> AsrState:
    """Load the ASR / VAD / diarization models once, at startup."""
    recognizer, asr_name, engine = _build_recognizer()

    vad_config = None
    if VAD_MODEL.is_file():
        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model = str(VAD_MODEL)
        vad_config.silero_vad.threshold = 0.2
        vad_config.silero_vad.min_silence_duration = 0.25
        vad_config.silero_vad.min_speech_duration = 0.25
        vad_config.silero_vad.max_speech_duration = 15.0
        vad_config.sample_rate = SAMPLE_RATE
        log(f"loaded VAD: {VAD_MODEL.name}")
    else:
        log(f"WARNING: no VAD model at {VAD_MODEL}; timestamps will be coarse")

    diarizer = None
    if DIAR_SEG_MODEL.is_file() and DIAR_EMB_MODEL.is_file():
        diarizer = _build_diarizer(-1)
        log("loaded diarization: pyannote-segmentation + 3dspeaker/eres2net")
    else:
        log("WARNING: diarization models missing; speaker labels will be absent")

    punctuator = None
    punct_model = _first_existing(
        PUNCT_DIR / "model.int8.onnx", PUNCT_DIR / "model.onnx"
    )
    if engine != "sensevoice":
        if punct_model is not None:
            punct_config = sherpa_onnx.OfflinePunctuationConfig(
                model=sherpa_onnx.OfflinePunctuationModelConfig(
                    ct_transformer=str(punct_model), num_threads=NUM_THREADS
                )
            )
            punctuator = sherpa_onnx.OfflinePunctuation(punct_config)
            log(f"loaded punctuation: {punct_model.name}")
        else:
            log(f"WARNING: no punctuation model in {PUNCT_DIR}; output will have no punctuation")

    return AsrState(
        recognizer=recognizer,
        vad_config=vad_config,
        diarizer=diarizer,
        asr_name=asr_name,
        engine=engine,
        recognizer_lang=ASR_LANGUAGE if engine == "sensevoice" else "",
        punctuator=punctuator,
    )


def decode_audio(path: Path) -> np.ndarray:
    """Decode any audio file to mono float32 at 16 kHz via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode('utf8', 'ignore')[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _vad_segments(samples: np.ndarray, vad_config: Any) -> list[tuple[float, float, np.ndarray]]:
    """Split the audio into speech chunks using Silero VAD.

    A fresh detector per call: the object keeps an absolute sample counter, so
    reusing one across requests would shift every timestamp by the length of
    the previously transcribed audio.
    """
    vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=100)
    window = vad_config.silero_vad.window_size
    buffer = np.empty(0, dtype=np.float32)
    out: list[tuple[float, float, np.ndarray]] = []
    pos = 0
    step = window
    while pos < len(samples):
        buffer = np.concatenate([buffer, samples[pos : pos + step]])
        pos += step
        while len(buffer) >= window:
            vad.accept_waveform(buffer[:window])
            buffer = buffer[window:]
            while not vad.empty():
                seg = vad.front
                out.append(
                    (
                        seg.start / SAMPLE_RATE,
                        (seg.start + len(seg.samples)) / SAMPLE_RATE,
                        np.asarray(seg.samples, dtype=np.float32),
                    )
                )
                vad.pop()
    vad.flush()
    while not vad.empty():
        seg = vad.front
        out.append(
            (
                seg.start / SAMPLE_RATE,
                (seg.start + len(seg.samples)) / SAMPLE_RATE,
                np.asarray(seg.samples, dtype=np.float32),
            )
        )
        vad.pop()
    return out


def _diarization_speakers(samples: np.ndarray, diarizer: Any) -> list[tuple[float, float, str]]:
    """Speaker segments over the whole recording."""
    result = diarizer.process(samples).sort_by_start_time()
    return [(float(seg.start), float(seg.end), str(seg.speaker)) for seg in result]


def _assign_speaker(
    start: float, end: float, speakers: list[tuple[float, float, str]]
) -> str | None:
    """Pick the speaker whose segment overlaps this phrase the most.

    Falls back to the temporally nearest speaker segment so that a phrase
    sitting between two speaker turns still gets a label.
    """
    best_id, best_overlap = None, 0.0
    for s_start, s_end, speaker in speakers:
        overlap = min(end, s_end) - max(start, s_start)
        if overlap > best_overlap:
            best_id, best_overlap = speaker, overlap
    if best_id is not None:
        return best_id

    nearest_id, nearest_gap = None, 5.0
    for s_start, s_end, speaker in speakers:
        gap = max(s_start - end, start - s_end, 0.0)
        if gap < nearest_gap:
            nearest_id, nearest_gap = speaker, gap
    return nearest_id


def transcribe_samples(
    state: AsrState,
    samples: np.ndarray,
    num_speakers: int | None = None,
    language: str | None = None,
) -> tuple[list[Segment], float]:
    """Run VAD -> ASR -> speaker assignment over the whole recording."""
    duration = len(samples) / SAMPLE_RATE
    recognizer = state.recognizer_for(language)

    speakers: list[tuple[float, float, str]] = []
    if state.diarizer is not None:
        diarizer = state.diarizer
        if num_speakers and num_speakers > 1:
            # A fixed speaker count needs its own clustering configuration.
            if num_speakers not in state.diarizer_cache:
                state.diarizer_cache[num_speakers] = _build_diarizer(int(num_speakers))
            diarizer = state.diarizer_cache[num_speakers]
        speakers = _diarization_speakers(samples, diarizer)
        log(f"diarization: {len(speakers)} segments, {len({s for _, _, s in speakers})} speakers")

    if state.vad_config is not None:
        chunks = _vad_segments(samples, state.vad_config)
    else:
        chunks = [(0.0, duration, samples)]

    log(f"asr ({state.engine}): {len(chunks)} chunks, lang={language or ''}")
    segments: list[Segment] = []
    for start, end, chunk in chunks:
        if len(chunk) < SAMPLE_RATE * 0.05:
            continue
        text = state.decode_chunk(chunk, recognizer)
        if not text:
            continue
        segments.append(
            Segment(
                start=start,
                end=end,
                text=text,
                speaker=_assign_speaker(start, end, speakers) if speakers else None,
            )
        )
    return segments, duration
