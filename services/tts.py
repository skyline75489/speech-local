"""TTS engine loading and synthesis for speech-local (sherpa-onnx).

Supports KittenTTS (English), Kokoro (zh/en), NeuTTS Mini 1 (zh), and
Supertonic 3 (31 languages). The ASR service imports this module; it has no
FastAPI dependency.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import sherpa_onnx

MODEL_DIR = Path(os.environ.get("ASR_MODEL_DIR", "~/.cache/speech-local/models")).expanduser()

# TTS engine: "kitten" (KittenTTS, English), "kokoro" (Kokoro, zh/en),
# "supertonic" (Supertonic 3, 31 languages), or "auto" (detect from TTS_MODEL_DIR).
TTS_ENGINE = os.environ.get("TTS_ENGINE", "auto").strip().lower()
TTS_DIR = Path(
    os.environ.get("TTS_MODEL_DIR", str(MODEL_DIR / "tts" / "kitten-nano-en-v0_8-fp32"))
).expanduser()
TTS_DEFAULT_SID_ENV = os.environ.get("TTS_DEFAULT_SID", "").strip()
TTS_DEFAULT_SPEED = float(os.environ.get("TTS_DEFAULT_SPEED", "1.0"))
TTS_DEFAULT_LANG = os.environ.get("TTS_DEFAULT_LANG", "en").strip() or "en"
TTS_DEFAULT_NUM_STEPS = int(os.environ.get("TTS_DEFAULT_NUM_STEPS", "5"))
TTS_MAX_CHARS = int(os.environ.get("TTS_MAX_CHARS", "4000"))
MOSS_REPO_DIR = Path(
    os.environ.get("MOSS_REPO_DIR", "~/Projects/MOSS-TTS-Nano")
).expanduser()
KITTEN2_MODEL = os.environ.get("KITTEN2_MODEL", "KittenML/kitten-tts-2")
KITTEN2_CACHE_DIR = Path(
    os.environ.get("KITTEN2_CACHE_DIR", str(MODEL_DIR / "tts" / "kitten-tts-2"))
).expanduser()
KITTEN2MINI_MODEL = os.environ.get("KITTEN2MINI_MODEL", "KittenML/kitten-tts-2-mini")

# "multilingual" is the composite engine: the zh engine reads zh, Supertonic 3
# covers en plus 30 more languages. Neither alone covers the set, so requests
# are routed by language. The zh engine is NeuTTS Mini 1 by default; setting
# TTS_ZH_ENGINE=kokoro switches back to Kokoro v1.0 (sherpa-onnx wires only the
# zh lexicon there). Both code paths stay wired.
TTS_ALT_ENGINE = os.environ.get("TTS_ALT_ENGINE", "supertonic").strip().lower()
TTS_ALT_MODEL_DIR = Path(
    os.environ.get(
        "TTS_ALT_MODEL_DIR",
        str(MODEL_DIR / "tts" / "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"),
    )
).expanduser()
TTS_ZH_ENGINE = os.environ.get("TTS_ZH_ENGINE", "neutts").strip().lower()
# NeuTTS Mini 1: a pinned seed makes the same text+voice always give the same
# audio (the library default draws a fresh random seed per call). Weights load
# from the local HF cache (HF_HUB_OFFLINE=1 in the unit); the 22 stock voices
# and the zh frontend ship inside the package.
NEUTTS_SEED = int(os.environ.get("NEUTTS_SEED", "0"))

# Supertonic 3's language table: everything except Chinese (Kokoro reads zh).
SUPERTONIC_LANGS = frozenset(
    """
    en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv
    nl pl pt ro ru sk sl sv tr uk vi
    """.split()
)
# Languages the multilingual primary engine reads (zh); everything else goes
# to the router, whatever the zh engine is.
ZH_LANGS = frozenset({"zh"})
# Supertonic's 10 styles, in voice.bin order (sha256 67d5209b... verified against
# the upstream export): sid 0-4 = F1-F5, sid 5-9 = M1-M5. Measured pitch agrees
# (0-4 ~190-245 Hz female, 5-9 ~95-148 Hz male). Display names are the ones from
# the official demo Space (F1-F5 = Sarah, Lily, Jessica, Olivia, Emily;
# M1-M5 = Alex, James, Robert, Sam, Daniel).
SUPERTONIC_VOICE_NAMES = (
    "Sarah",
    "Lily",
    "Jessica",
    "Olivia",
    "Emily",
    "Alex",
    "James",
    "Robert",
    "Sam",
    "Daniel",
)
# Olivia (F4, sid 3) and Robert (M3, sid 7).
SUPERTONIC_GENDER_VOICES = {"female": 3, "male": 7}

# Speaker order of kokoro-multi-lang-v1_1/voices.bin (verified byte-for-byte
# against the upstream voices/*.pt tensors). /v1/audio/speech accepts either
# a name or a speaker id.
KOKORO_VOICE_NAMES = tuple(
    """
    af_maple af_sol bf_vale zf_001 zf_002 zf_003 zf_004 zf_005 zf_006 zf_007
    zf_008 zf_017 zf_018 zf_019 zf_021 zf_022 zf_023 zf_024 zf_026 zf_027
    zf_028 zf_032 zf_036 zf_038 zf_039 zf_040 zf_042 zf_043 zf_044 zf_046
    zf_047 zf_048 zf_049 zf_051 zf_059 zf_060 zf_067 zf_070 zf_071 zf_072
    zf_073 zf_074 zf_075 zf_076 zf_077 zf_078 zf_079 zf_083 zf_084 zf_085
    zf_086 zf_087 zf_088 zf_090 zf_092 zf_093 zf_094 zf_099 zm_009 zm_010
    zm_011 zm_012 zm_013 zm_014 zm_015 zm_016 zm_020 zm_025 zm_029 zm_030
    zm_031 zm_033 zm_034 zm_035 zm_037 zm_041 zm_045 zm_050 zm_052 zm_053
    zm_054 zm_055 zm_056 zm_057 zm_058 zm_061 zm_062 zm_063 zm_064 zm_065
    zm_066 zm_068 zm_069 zm_080 zm_081 zm_082 zm_089 zm_091 zm_095 zm_096
    zm_097 zm_098 zm_100
    """.split()
)
# Speaker order of kokoro-multi-lang-v1_0/voices.bin (Kokoro-82M v1.0, 54 voices).
# Native English voices 0..44, Chinese voices 45..52, Spanish em_santa 53.
KOKORO_V1_0_VOICE_NAMES = tuple(
    """
    af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova
    af_river af_sarah af_sky am_adam am_echo am_eric am_fenrir am_liam
    am_michael am_onyx am_puck am_santa bf_alice bf_emma bf_isabella bf_lily
    bm_daniel bm_fable bm_george bm_lewis ef_dora em_alex ff_siwis hf_alpha
    hf_beta hm_omega hm_psi if_sara im_nicola jf_alpha jf_gongitsune jf_nezumi
    jf_tebukuro jm_kumo pf_dora pm_alex pm_santa zf_xiaobei zf_xiaoni
    zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi zm_yunxia zm_yunyang em_santa
    """.split()
)


def kokoro_voice_names() -> tuple[str, ...]:
    """Return the voice table matching the configured Kokoro checkpoint."""
    if "v1_0" in TTS_DIR.name.lower():
        return KOKORO_V1_0_VOICE_NAMES
    return KOKORO_VOICE_NAMES


# Clients only pick a gender; the concrete speaker is chosen by language so a
# native voice always reads its own language. Unknown locales fall back to en.
KOKORO_V1_0_GENDER_VOICES: dict[str, dict[str, str]] = {
    "zh": {"female": "zf_xiaoxiao", "male": "zm_yunyang"},
    "en": {"female": "af_sarah", "male": "am_eric"},
}
KOKORO_V1_1_GENDER_VOICES: dict[str, dict[str, str]] = {
    "zh": {"female": "zf_078", "male": "zm_009"},
    "en": {"female": "af_maple", "male": "af_maple"},
}
# NeuTTS Mini 1 stock zh voices (female, male). The model ships 22 voices
# across 9 languages, but the service exposes only female/male and routes zh
# to this engine, so only the zh pair is wired.
NEUTTS_ZH_VOICES = ("mei", "wei")
NEUTTS_GENDER_VOICES: dict[str, dict[str, str]] = {
    "zh": {"female": "mei", "male": "wei"},
}
EXPOSED_VOICES = ({"id": "female", "name": "Female"}, {"id": "male", "name": "Male"})
# OpenAI voice names clients send by habit; all of them mean "use the default".
DEFAULT_VOICES = frozenset(
    {
        None,
        "",
        "default",
        "alloy",
        "ash",
        "ballad",
        "coral",
        "echo",
        "sage",
        "shimmer",
        "verse",
        "marin",
        "cedar",
        "aiden",
        "kokoro",
    }
)


def gender_voices() -> dict[str, dict[str, str]]:
    """Language -> gender -> concrete Kokoro voice name."""
    return (
        KOKORO_V1_0_GENDER_VOICES
        if "v1_0" in TTS_DIR.name.lower()
        else KOKORO_V1_1_GENDER_VOICES
    )


def resolve_gender_voice(state: TtsState, gender: str, lang: str) -> int:
    aliases = gender_voices()
    name = aliases.get(lang, aliases["en"])[gender]
    return state.voice_aliases[name]


# Speaker order of KittenTTS v0.8 voices.bin (expr-voice-2-m, 2-f, 3-m, ...).
KITTEN_VOICE_NAMES = ("Jasper", "Bella", "Bruno", "Luna", "Hugo", "Rosie", "Leo", "Kiki")
KITTEN_EXPR_VOICES = (
    "expr-voice-2-m",
    "expr-voice-2-f",
    "expr-voice-3-m",
    "expr-voice-3-f",
    "expr-voice-4-m",
    "expr-voice-4-f",
    "expr-voice-5-m",
    "expr-voice-5-f",
)

# Non-wav formats are encoded by ffmpeg. `pcm` is raw little-endian s16le mono.
# Paseo's web UI expects PCM at 24 kHz, so pcm is resampled to TTS_PCM_RATE.
TTS_PCM_RATE = int(os.environ.get("TTS_PCM_RATE", "24000"))
_TTS_CODECS: dict[str, tuple[list[str], str]] = {
    "mp3": (["libmp3lame", "-b:a", "192k", "-f", "mp3"], "audio/mpeg"),
    "opus": (["libopus", "-b:a", "96k", "-f", "opus"], "audio/opus"),
    "flac": (["flac", "-f", "flac"], "audio/flac"),
    "pcm": (["pcm_s16le", "-ar", str(TTS_PCM_RATE), "-f", "s16le"], "audio/pcm"),
}
TTS_FORMATS = ("wav", *_TTS_CODECS)
# Streaming pcm inserts a controlled gap between consecutive sentences instead
# of letting each sentence carry its own leading/trailing silence.
TTS_SENTENCE_GAP = float(os.environ.get("TTS_SENTENCE_GAP", "0.10"))
# Split after sentence-ending punctuation. The period branch only fires when the
# period is NOT preceded by a digit, so numbered-list markers ("1." "2.") stay
# attached to their item instead of becoming dangling one-word "sentences".
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;…])\s*|(?<=\D\.)(?=\s+|$)")
# Language detection for clients that send no 'lang'. lingua is the only
# detector; without it, requests fall back to TTS_DEFAULT_LANG.
try:
    from lingua import LanguageDetectorBuilder

    _DETECTOR = LanguageDetectorBuilder.from_all_languages().build()
except ImportError:  # pragma: no cover - optional dependency
    _DETECTOR = None


def _lingua_code(language: Any) -> str:
    iso = getattr(language, "iso_code_639_1", None)
    code = (getattr(iso, "name", "") or "").lower()
    return "nb" if code == "no" else code


def detect_text_lang(text: str) -> str:
    """ISO code for the text's language, or the configured default.

    Only codes with a wired voice are returned: zh stays on the primary
    engine, the rest of SUPERTONIC_LANGS go to the router engine, and anything
    else falls back to TTS_DEFAULT_LANG.
    """
    if _DETECTOR is None or not text.strip():
        return TTS_DEFAULT_LANG
    values = _DETECTOR.compute_language_confidence_values(text)
    if not values or values[0].value <= 0:
        return TTS_DEFAULT_LANG
    code = _lingua_code(values[0].language)
    if code in ZH_LANGS or code in SUPERTONIC_LANGS:
        return code
    return TTS_DEFAULT_LANG


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation, keeping the punctuation attached."""
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text.strip())]
    sentences: list[str] = []
    for part in parts:
        if not part:
            continue
        if sentences and len(part) == 1 and not part.isalnum():
            sentences[-1] += part
        else:
            sentences.append(part)
    return sentences or [text.strip()]


def trim_silence(
    samples: np.ndarray, sample_rate: int, *, threshold: float = 0.004, max_trim_s: float = 0.15
) -> np.ndarray:
    """Trim near-silence at both ends with a 10 ms safety margin and a trim cap."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    loud = np.flatnonzero(np.abs(x) >= threshold)
    if loud.size == 0:
        return x
    pad = int(sample_rate * 0.01)
    limit = int(sample_rate * max_trim_s)
    head = max(0, min(int(loud[0]) - pad, limit))
    tail = max(0, min(x.size - 1 - int(loud[-1]) - pad, limit))
    end = x.size - tail
    return x[head:end] if end > head else x


@dataclass
class TtsState:
    tts: Any | None = None
    name: str | None = None
    # Public engine name. "multilingual" when a router is attached, otherwise
    # the concrete engine.
    engine: str | None = None
    # The engine that actually loads behind `engine`.
    base_engine: str | None = None
    default_sid: int = 0
    voice_aliases: dict[str, int] = field(default_factory=dict)
    # Engine serving languages `base_engine` cannot pronounce.
    router: TtsState | None = None
    router_langs: frozenset[str] = frozenset()

    @property
    def ready(self) -> bool:
        return self.tts is not None

    def route(self, lang: str) -> TtsState:
        """The state that can actually pronounce `lang`."""
        if self.router is not None and lang in self.router_langs:
            return self.router
        return self


class MossTtsAdapter:
    """Wrap MOSS-TTS-Nano's OnnxTtsRuntime in sherpa_onnx.OfflineTts' shape."""

    def __init__(self, runtime: Any, voice_names: list[str]) -> None:
        self.runtime = runtime
        self.voice_names = voice_names
        self.num_speakers = len(voice_names)
        self.sample_rate = int(runtime.codec_meta["codec_config"]["sample_rate"])

    def generate(self, text: str, sid: int = 0, speed: float = 1.0) -> Any:
        voice = self.voice_names[sid] if 0 <= sid < len(self.voice_names) else self.voice_names[0]
        result = self.runtime.synthesize(
            text=text,
            voice=voice,
            streaming=True,
            enable_wetext=False,
            enable_normalize_tts_text=True,
        )
        waveform = np.asarray(result["waveform"], dtype=np.float32)
        if waveform.ndim == 2 and waveform.shape[1] > 1:
            waveform = waveform.mean(axis=1)
        else:
            waveform = waveform.reshape(-1)
        rate = int(result["sample_rate"])
        if speed != 1.0:
            import soxr

            waveform = soxr.resample(waveform.astype(np.float64), rate, rate * speed).astype(np.float32)
        return SimpleNamespace(samples=waveform, sample_rate=rate)


class NeuTtsAdapter:
    """Wrap NeuTTS Mini 1 in sherpa_onnx.OfflineTts' shape (zh only)."""

    def __init__(self, tts: Any, voice_names: list[str], language: str = "zh") -> None:
        self.tts = tts
        self.voice_names = voice_names
        self.num_speakers = len(voice_names)
        self.sample_rate = int(tts.sample_rate)
        self.language = language

    def generate(self, text: str, sid: int = 0, speed: float = 1.0) -> Any:
        voice = self.voice_names[sid] if 0 <= sid < len(self.voice_names) else self.voice_names[0]
        samples = np.asarray(self.tts.infer(text, speaker=voice, language=self.language), dtype=np.float32)
        rate = self.sample_rate
        if speed != 1.0:
            import soxr

            samples = soxr.resample(samples.astype(np.float64), rate, rate * speed).astype(np.float32)
        return SimpleNamespace(samples=samples.reshape(-1), sample_rate=rate)


class KittenTts2Adapter:
    """Wrap kitten_tts_cpp.KittenTTS (KittenTTS 2 Ternary) in OfflineTts' shape."""

    def __init__(self, tts: Any) -> None:
        self.tts = tts
        self.voice_names = list(tts.available_voices)
        self.num_speakers = len(self.voice_names)
        self.sample_rate = int(tts.sample_rate)

    def generate(self, text: str, sid: int = 0, speed: float = 1.0) -> Any:
        voice = self.voice_names[sid] if 0 <= sid < len(self.voice_names) else self.voice_names[0]
        samples = np.asarray(self.tts.generate(text, voice=voice), dtype=np.float32)
        rate = self.sample_rate
        if speed != 1.0:
            import soxr

            samples = soxr.resample(samples.astype(np.float64), rate, rate * speed).astype(np.float32)
        return SimpleNamespace(samples=samples, sample_rate=rate)


class KittenTts2MiniAdapter:
    """Wrap kittenml.KittenTTS (KittenTTS 2 mini ONNX) in OfflineTts' shape."""

    def __init__(self, tts: Any) -> None:
        self.tts = tts
        self.voice_names = [str(v["name"]) for v in tts.voices()]
        self.num_speakers = len(self.voice_names)
        self.sample_rate = int(tts.sample_rate)

    def generate(self, text: str, sid: int = 0, speed: float = 1.0) -> Any:
        voice = self.voice_names[sid] if 0 <= sid < len(self.voice_names) else self.voice_names[0]
        samples = np.asarray(self.tts.generate(text, voice=voice, speed=speed), dtype=np.float32)
        return SimpleNamespace(samples=samples, sample_rate=self.sample_rate)


def _log(msg: str) -> None:
    print(f"[speech] {msg}", flush=True)


def _first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def _detect_tts_engine() -> str:
    if TTS_ENGINE in (
        "kitten",
        "kitten2",
        "kitten2mini",
        "kokoro",
        "supertonic",
        "moss",
        "neutts",
        "multilingual",
    ):
        return TTS_ENGINE
    if TTS_ENGINE == "auto" and "moss" in TTS_DIR.name.lower():
        return "moss"
    if TTS_ENGINE not in ("", "auto"):
        _log(f"WARNING: unknown TTS_ENGINE '{TTS_ENGINE}'; auto-detecting from {TTS_DIR}")
    if (
        _first_existing(
            TTS_DIR / "duration_predictor.int8.onnx", TTS_DIR / "duration_predictor.onnx"
        )
        is not None
    ):
        return "supertonic"
    if "supertonic" in TTS_DIR.name.lower():
        return "supertonic"
    if _first_existing(TTS_DIR / "model.fp32.onnx", TTS_DIR / "model.int8.onnx") is not None:
        return "kitten"
    if "kitten" in TTS_DIR.name.lower():
        return "kitten"
    return "kokoro"


def _tts_default_sid(engine: str) -> int:
    if TTS_DEFAULT_SID_ENV:
        if engine in ("moss", "kitten2", "kitten2mini") and not TTS_DEFAULT_SID_ENV.strip().isdigit():
            return 0  # voice name resolved to an index in _build_tts
        return int(TTS_DEFAULT_SID_ENV)
    # KittenTTS: 1 = Bella (female). Kokoro v1_0: 9 = af_sarah;
    # Kokoro v1.1-zh: 45 = zf_078. Supertonic: speaker style id (0-9 in v3).
    if engine == "kitten":
        return 1
    if engine == "supertonic":
        return SUPERTONIC_GENDER_VOICES["female"]  # Olivia
    if engine == "moss":
        return 0  # resolved to a voice name index in _build_tts
    if engine == "neutts":
        return 0  # mei (female); resolved to a voice name index in _build_tts
    return 9 if "v1_0" in TTS_DIR.name.lower() else 45


def _tts_voice_aliases(engine: str) -> dict[str, int]:
    if engine == "kitten":
        aliases = {name.lower(): i for i, name in enumerate(KITTEN_VOICE_NAMES)}
        aliases.update({name.lower(): i for i, name in enumerate(KITTEN_EXPR_VOICES)})
        return aliases
    if engine in ("supertonic", "moss", "kitten2", "kitten2mini", "neutts"):
        return {}
    return {name.lower(): i for i, name in enumerate(kokoro_voice_names())}


def _build_tts(engine: str | None = None, model_dir: Path | None = None) -> TtsState:
    tts_dir = model_dir or TTS_DIR
    # "multilingual" is a zh engine plus a router; the router is attached by load_tts().
    requested = engine or _detect_tts_engine()
    if requested == "multilingual":
        engine = TTS_ZH_ENGINE if TTS_ZH_ENGINE in ("neutts", "kokoro") else "kokoro"
        if engine != TTS_ZH_ENGINE:
            _log(f"WARNING: unknown TTS_ZH_ENGINE '{TTS_ZH_ENGINE}'; zh stays on kokoro")
    else:
        engine = requested
    default_sid = _tts_default_sid(engine)
    aliases = _tts_voice_aliases(engine)

    if engine == "kitten2mini":
        from kittenml import KittenTTS as KittenTTS2Mini

        t_tts = time.time()
        tts = KittenTTS2Mini(KITTEN2MINI_MODEL)
        adapter = KittenTts2MiniAdapter(tts)
        aliases = {name.lower(): i for i, name in enumerate(adapter.voice_names)}
        default_sid = 0
        if TTS_DEFAULT_SID_ENV:
            wanted = TTS_DEFAULT_SID_ENV.strip().lower()
            default_sid = aliases.get(wanted, int(wanted) if wanted.isdigit() else 0)
        name = "kitten-tts-2-mini"
        _log(
            f"loaded TTS: {name} [{engine}] "
            f"({adapter.num_speakers} voices, {adapter.sample_rate} Hz, {time.time() - t_tts:.2f}s)"
        )
        return TtsState(
            tts=adapter,
            name=name,
            engine=requested,
            base_engine=engine,
            default_sid=default_sid,
            voice_aliases=aliases,
        )

    if engine == "kitten2":
        from kitten_tts_cpp import KittenTTS as KittenTTS2

        t_tts = time.time()
        local = (KITTEN2_CACHE_DIR / "config.json").is_file()
        tts = KittenTTS2(
            model_name=str(KITTEN2_CACHE_DIR if local else KITTEN2_MODEL),
            decoder=os.environ.get("KITTEN2_DECODER", "student_w4"),
            threads=int(os.environ.get("KITTEN2_THREADS", "8")),
            offline=local,
        )
        adapter = KittenTts2Adapter(tts)
        aliases = {name.lower(): i for i, name in enumerate(adapter.voice_names)}
        default_sid = 0
        if TTS_DEFAULT_SID_ENV:
            wanted = TTS_DEFAULT_SID_ENV.strip().lower()
            default_sid = aliases.get(wanted, int(wanted) if wanted.isdigit() else 0)
        name = "kitten-tts-2"
        _log(
            f"loaded TTS: {name} [{engine}] "
            f"({adapter.num_speakers} voices, {adapter.sample_rate} Hz, {time.time() - t_tts:.2f}s)"
        )
        return TtsState(
            tts=adapter,
            name=name,
            engine=requested,
            base_engine=engine,
            default_sid=default_sid,
            voice_aliases=aliases,
        )

    if engine == "moss":
        if str(MOSS_REPO_DIR) not in sys.path:
            sys.path.insert(0, str(MOSS_REPO_DIR))
        from onnx_tts_runtime import OnnxTtsRuntime

        t_tts = time.time()
        runtime = OnnxTtsRuntime(
            model_dir=str(tts_dir),
            # Benchmarked: 2-4 threads beat 8 (contention); 2 leaves cores for
            # the ASR running in the same service.
            thread_count=int(os.environ.get("MOSS_THREADS", "2")),
            execution_provider="cpu",
        )
        voices = [
            str(v.get("voice", v)) if isinstance(v, dict) else str(v)
            for v in runtime.manifest.get("builtin_voices", [])
        ]
        aliases = {name.lower(): i for i, name in enumerate(voices)}
        if TTS_DEFAULT_SID_ENV:
            wanted = TTS_DEFAULT_SID_ENV.strip().lower()
            default_sid = aliases.get(wanted, int(wanted) if wanted.isdigit() else aliases.get("ava", 0))
        tts = MossTtsAdapter(runtime, voices)
        name = "moss-tts-nano"
        _log(
            f"loaded TTS: {name} [{engine}] "
            f"({tts.num_speakers} voices, {tts.sample_rate} Hz, {time.time() - t_tts:.2f}s)"
        )
        return TtsState(
            tts=tts,
            name=name,
            engine=requested,
            base_engine=engine,
            default_sid=default_sid,
            voice_aliases=aliases,
        )
    if engine == "neutts":
        try:
            from neutts import NeuTTSMini

            t_tts = time.time()
            tts = NeuTTSMini(seed=NEUTTS_SEED)
            adapter = NeuTtsAdapter(tts, list(NEUTTS_ZH_VOICES))
            aliases = {name.lower(): i for i, name in enumerate(NEUTTS_ZH_VOICES)}
            default_sid = 0
            if TTS_DEFAULT_SID_ENV:
                wanted = TTS_DEFAULT_SID_ENV.strip().lower()
                n = len(NEUTTS_ZH_VOICES)
                default_sid = aliases.get(wanted, int(wanted) if wanted.isdigit() and int(wanted) < n else 0)
            name = "neutts-mini-1"
            _log(
                f"loaded TTS: {name} [{engine}] "
                f"({adapter.num_speakers} voices, {adapter.sample_rate} Hz, {time.time() - t_tts:.2f}s)"
            )
            return TtsState(
                tts=adapter,
                name=name,
                engine=requested,
                base_engine=engine,
                default_sid=default_sid,
                voice_aliases=aliases,
            )
        except Exception as exc:  # keep zh serving on Kokoro if NeuTTS is unusable
            _log(f"WARNING: NeuTTS unavailable ({exc}); falling back to kokoro for zh")
            engine = "kokoro"
            default_sid = _tts_default_sid(engine)
            aliases = _tts_voice_aliases(engine)
    model = _first_existing(
        tts_dir / "model.fp32.onnx",
        tts_dir / "model.int8.onnx",
        tts_dir / "model.onnx",
    )
    voices = tts_dir / "voices.bin"
    tokens = tts_dir / "tokens.txt"
    lexicon = tts_dir / "lexicon-en-us.txt"
    missing = []
    if engine == "supertonic":
        required = {
            "duration_predictor": _first_existing(
                tts_dir / "duration_predictor.int8.onnx", tts_dir / "duration_predictor.onnx"
            ),
            "text_encoder": _first_existing(
                tts_dir / "text_encoder.int8.onnx", tts_dir / "text_encoder.onnx"
            ),
            "vector_estimator": _first_existing(
                tts_dir / "vector_estimator.int8.onnx", tts_dir / "vector_estimator.onnx"
            ),
            "vocoder": _first_existing(tts_dir / "vocoder.int8.onnx", tts_dir / "vocoder.onnx"),
            "tts_json": tts_dir / "tts.json",
            "unicode_indexer": tts_dir / "unicode_indexer.bin",
            "voice_style": tts_dir / "voice.bin",
        }
        missing = [
            name for name, path in required.items() if path is None or not Path(path).is_file()
        ]
        if missing:
            _log(
                f"INFO: no {engine} TTS model in {tts_dir} "
                f"(missing {', '.join(missing)}); /v1/audio/speech disabled"
            )
            return TtsState(engine=requested, base_engine=engine, default_sid=default_sid, voice_aliases=aliases)
    else:
        if model is None:
            missing.append("model")
        if not voices.is_file():
            missing.append("voices.bin")
        if not tokens.is_file():
            missing.append("tokens.txt")
        if engine == "kitten" and not lexicon.is_file():
            missing.append("lexicon-en-us.txt")
        if missing:
            _log(
                f"INFO: no {engine} TTS model in {tts_dir} "
                f"(missing {', '.join(missing)}); /v1/audio/speech disabled"
            )
            return TtsState(engine=requested, base_engine=engine, default_sid=default_sid, voice_aliases=aliases)

    t_tts = time.time()
    if engine == "kitten":
        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kitten=sherpa_onnx.OfflineTtsKittenModelConfig(
                    model=str(model),
                    voices=str(voices),
                    tokens=str(tokens),
                    lexicon=str(lexicon),
                ),
                num_threads=_num_threads(),
                provider="cpu",
            ),
            max_num_sentences=1,
        )
    elif engine == "supertonic":

        def pick(name: str) -> str:
            return str(_first_existing(tts_dir / f"{name}.int8.onnx", tts_dir / f"{name}.onnx"))

        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                supertonic=sherpa_onnx.OfflineTtsSupertonicModelConfig(
                    duration_predictor=pick("duration_predictor"),
                    text_encoder=pick("text_encoder"),
                    vector_estimator=pick("vector_estimator"),
                    vocoder=pick("vocoder"),
                    tts_json=str(tts_dir / "tts.json"),
                    unicode_indexer=str(tts_dir / "unicode_indexer.bin"),
                    voice_style=str(tts_dir / "voice.bin"),
                ),
                num_threads=_num_threads(),
                provider="cpu",
            ),
            max_num_sentences=1,
        )
    else:
        lexicons = [
            str(p)
            for p in (tts_dir / "lexicon-us-en.txt", tts_dir / "lexicon-zh.txt")
            if p.is_file()
        ]
        fsts = [
            str(p)
            for p in (tts_dir / "phone-zh.fst", tts_dir / "date-zh.fst", tts_dir / "number-zh.fst")
            if p.is_file()
        ]
        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(model),
                    voices=str(voices),
                    tokens=str(tokens),
                    data_dir=str(tts_dir / "espeak-ng-data")
                    if (tts_dir / "espeak-ng-data").is_dir()
                    else "",
                    dict_dir=str(tts_dir / "dict") if (tts_dir / "dict").is_dir() else "",
                    lexicon=",".join(lexicons),
                ),
                num_threads=_num_threads(),
                provider="cpu",
            ),
            rule_fsts=",".join(fsts),
            max_num_sentences=1,
        )
    tts = sherpa_onnx.OfflineTts(tts_cfg)
    name = tts_dir.name
    _log(
        f"loaded TTS: {name} [{engine}] "
        f"({tts.num_speakers} speakers, {tts.sample_rate} Hz, {time.time() - t_tts:.2f}s)"
    )
    return TtsState(
        tts=tts,
        name=name,
        engine=requested,
        base_engine=engine,
        default_sid=default_sid,
        voice_aliases=aliases,
    )


def _num_threads() -> int:
    return int(os.environ.get("ASR_NUM_THREADS", "0")) or (os.cpu_count() or 4)


def load_tts() -> TtsState:
    state = _build_tts()
    if state.engine == "multilingual" and state.ready and TTS_ALT_MODEL_DIR.is_dir():
        router = _build_tts(engine=TTS_ALT_ENGINE, model_dir=TTS_ALT_MODEL_DIR)
        if router.ready:
            state.router = router
            state.router_langs = SUPERTONIC_LANGS
            _log(
                f"multilingual: {state.name} reads zh, {router.name} reads "
                f"{len(SUPERTONIC_LANGS)} other languages"
            )
        else:
            _log(f"WARNING: {TTS_ALT_ENGINE} router unavailable; zh/en only")
    return state


def encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def transcode_audio(wav_bytes: bytes, fmt: str) -> tuple[bytes, str]:
    if fmt == "wav":
        return wav_bytes, "audio/wav"
    if fmt not in _TTS_CODECS:
        raise ValueError(f"unsupported response_format: {fmt}")
    args, mime = _TTS_CODECS[fmt]
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-c:a", *args, "pipe:1"],
        input=wav_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed: {proc.stderr.decode('utf-8', errors='replace')}")
    return proc.stdout, mime


def generate_samples(
    state: TtsState,
    text: str,
    sid: int,
    speed: float,
    *,
    lang: str | None = None,
    num_steps: int | None = None,
) -> tuple[np.ndarray, int]:
    """Generate float32 PCM for one text chunk (blocking, CPU-heavy)."""
    tts = state.tts
    if tts is None:
        raise RuntimeError("TTS model not loaded")
    if state.base_engine == "supertonic":
        cfg = sherpa_onnx.GenerationConfig()
        cfg.sid = sid
        cfg.speed = speed
        if num_steps is not None:
            cfg.num_steps = int(num_steps)
        if lang:
            cfg.extra["lang"] = lang
        audio = tts.generate(text, cfg)
    else:
        audio = tts.generate(text, sid=sid, speed=speed)
    return np.asarray(audio.samples, dtype=np.float32).reshape(-1), int(audio.sample_rate)


def synthesize(
    state: TtsState,
    text: str,
    sid: int,
    speed: float,
    fmt: str,
    *,
    lang: str | None = None,
    num_steps: int | None = None,
    trim: bool = True,
) -> tuple[bytes, str, float, int]:
    """Run the (blocking, CPU-heavy) TTS + ffmpeg encode off the event loop."""
    samples, rate = generate_samples(state, text, sid, speed, lang=lang, num_steps=num_steps)
    if trim:
        samples = trim_silence(samples, rate)
    wav_bytes = encode_wav_bytes(samples, rate)
    out_bytes, mime = transcode_audio(wav_bytes, fmt)
    duration = len(samples) / rate if rate else 0.0
    out_rate = TTS_PCM_RATE if fmt == "pcm" else rate
    return out_bytes, mime, duration, out_rate


def resolve_voice(
    state: TtsState, raw_voice: Any, lang: str | None = None
) -> tuple[TtsState | None, int | None, str | None]:
    """Return (engine_state, sid, error_message).

    'male'/'female' and the OpenAI default aliases resolve to a native voice for
    the text's language, routed to the engine that can pronounce it. Explicit
    voice names and numeric ids bypass the router.
    """
    voice_name = raw_voice.strip().lower() if isinstance(raw_voice, str) else ""
    resolved_lang = (lang or TTS_DEFAULT_LANG).split("-")[0].lower()

    if voice_name not in ("male", "female") and raw_voice not in DEFAULT_VOICES:
        if voice_name in state.voice_aliases:
            return state, state.voice_aliases[voice_name], None
        try:
            return state, int(raw_voice), None
        except (TypeError, ValueError):
            hint = {
                "kokoro": "pass 'male' or 'female' or",
                "kitten": "pass a Kitten voice name (e.g. Bella) or",
            }.get(state.base_engine, "pass a")
            assert state.tts is not None
            return None, None, (
                f"invalid voice '{raw_voice}': {hint} "
                f"integer speaker id 0..{state.tts.num_speakers - 1}"
            )

    gender = voice_name if voice_name in ("male", "female") else "female"
    target = state.route(resolved_lang)
    if target.base_engine == "kokoro":
        return target, resolve_gender_voice(target, gender, resolved_lang), None
    if target.base_engine == "neutts":
        aliases = NEUTTS_GENDER_VOICES
        name = aliases.get(resolved_lang, aliases["zh"])[gender]
        return target, target.voice_aliases[name], None
    if target.base_engine == "supertonic":
        return target, SUPERTONIC_GENDER_VOICES[gender], None
    return target, target.default_sid, None


def voices_payload(state: TtsState) -> dict[str, Any]:
    assert state.tts is not None
    engine = state.base_engine
    if engine == "kitten":
        voices = [{"id": name, "name": name} for name in KITTEN_VOICE_NAMES]
    elif engine in ("moss", "kitten2", "kitten2mini"):
        voices = [{"id": name, "name": name} for name in state.tts.voice_names]
    elif engine == "supertonic":
        names = SUPERTONIC_VOICE_NAMES
        voices = [
            {"id": str(i), "name": names[i] if i < len(names) else f"Speaker {i}"}
            for i in range(state.tts.num_speakers)
        ]
    else:
        voices = [dict(v) for v in EXPOSED_VOICES]
    payload: dict[str, Any] = {
        "model": state.name,
        "engine": state.engine,
        "base_engine": engine,
        "num_speakers": state.tts.num_speakers,
        # The voice a default (gender-less) request for TTS_DEFAULT_LANG gets,
        # following the same routing as /v1/audio/speech.
        "default_sid": resolve_voice(state, None, lang=TTS_DEFAULT_LANG)[1],
        "voices": voices,
        "sample_rate": state.tts.sample_rate,
    }
    if state.router is not None:
        payload["router"] = {
            "engine": state.router.engine,
            "model": state.router.name,
            "languages": sorted(state.router_langs),
            "num_speakers": state.router.tts.num_speakers if state.router.tts else 0,
        }
    if engine == "supertonic":
        payload["default_lang"] = TTS_DEFAULT_LANG
        payload["default_num_steps"] = TTS_DEFAULT_NUM_STEPS
    return payload
