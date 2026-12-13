import io
import time

import av
import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE_HZ = 16000  # DERIVED: Whisper input rate (Radford et al., 2022, arXiv:2212.04356)
S16_FULL_SCALE = 32768.0  # DERIVED: 16-bit signed PCM full scale
WINDOW_S = 30.0  # DERIVED: Whisper encoder window, every segment padded to it (same source)

SETTINGS = {
    "model": "small",
    "device": "cpu",
    "compute_type": "int8",
    "language": "en",
    "task": "transcribe",
    "beam_size": 5,  # ASSUMED: library default and the setting of the published CPU benchmark
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "without_timestamps": True,
    "vad_filter": False,
}
_MODEL_KEYS = ("model", "device", "compute_type")


def load_model(cpu_threads, settings=SETTINGS, download_root=None):
    """faster-whisper model with the fixed settings and the given CPU thread count."""
    return WhisperModel(settings["model"], device=settings["device"],
                        compute_type=settings["compute_type"], cpu_threads=cpu_threads,
                        num_workers=1, download_root=download_root)


def decode(mp3_bytes):
    """Mono float32 samples at the Whisper input rate; same steps as faster_whisper.decode_audio."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE_HZ)
    chunks = []
    with av.open(io.BytesIO(mp3_bytes), mode="r") as container:
        for frame in container.decode(audio=0):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
    for f in resampler.resample(None):
        chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / S16_FULL_SCALE


def n_windows(duration_s):
    """Number of encoder windows a clip of the given duration (s) occupies."""
    return np.maximum(1, np.ceil(np.asarray(duration_s, dtype=float) / WINDOW_S)).astype(int)


def transcribe_one(model, samples, settings=SETTINGS):
    """Text, token count, segment count and wall time (s) of one clip."""
    kw = {k: v for k, v in settings.items() if k not in _MODEL_KEYS}
    t0 = time.perf_counter()
    segments, _ = model.transcribe(samples, **kw)
    segs = list(segments)
    t = time.perf_counter() - t0
    return {
        "text": "".join(s.text for s in segs).strip(),
        "n_tokens": int(sum(len(s.tokens) for s in segs)),
        "n_segments": len(segs),
        "t_s": t,
    }


def fit_fixed_cost(n_tokens, t_s):
    """Least-squares fit t = a + b n; returns a (s), b (s per token) and R^2."""
    n = np.asarray(n_tokens, dtype=float)
    t = np.asarray(t_s, dtype=float)
    X = np.column_stack([np.ones_like(n), n])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    resid = t - X @ coef
    r2 = 1.0 - resid @ resid / ((t - t.mean()) @ (t - t.mean()))
    return float(coef[0]), float(coef[1]), float(r2)


def choose_threads(rates, tol):
    """Fewest threads whose rate lies within tol (fraction) of the best rate."""
    best = max(rates.values())
    return min(k for k, v in rates.items() if v >= (1.0 - tol) * best)
