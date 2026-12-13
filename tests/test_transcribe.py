import io
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest

from rcl import transcribe


def test_window_count_boundaries():
    got = transcribe.n_windows([0.05, 30.0, 30.01, 60.0, 256.0])
    assert list(got) == [1, 1, 2, 2, 9]


class _FakeModel:
    def __init__(self, pause_s):
        self.pause_s, self.kw = pause_s, None

    def transcribe(self, samples, **kw):
        self.kw = kw

        def gen():
            time.sleep(self.pause_s)
            yield SimpleNamespace(text=" box box", tokens=[1, 2, 3])
            yield SimpleNamespace(text=" this lap", tokens=[4, 5])
        return gen(), None


def test_transcribe_one_consumes_segments_and_times_them():
    m = _FakeModel(pause_s=0.05)
    r = transcribe.transcribe_one(m, np.zeros(16000, dtype=np.float32))
    assert r["text"] == "box box this lap" and r["n_tokens"] == 5 and r["n_segments"] == 2
    assert r["t_s"] >= 0.05


def test_transcribe_one_passes_only_decoding_settings():
    m = _FakeModel(pause_s=0.0)
    transcribe.transcribe_one(m, np.zeros(10, dtype=np.float32))
    assert m.kw["language"] == "en" and m.kw["temperature"] == 0.0
    assert not {"model", "device", "compute_type"} & set(m.kw)


def test_fixed_cost_fit_recovers_synthetic_intercept():
    rng = np.random.default_rng(3)
    n = rng.integers(5, 60, size=200)
    t = 4.0 + 0.05 * n + rng.normal(0, 0.2, size=200)
    a, b, r2 = transcribe.fit_fixed_cost(n, t)
    assert abs(a - 4.0) / 4.0 < 0.05 and abs(b - 0.05) / 0.05 < 0.2 and r2 > 0.5


def test_fixed_cost_fit_detects_wrong_intercept():
    rng = np.random.default_rng(3)
    n = rng.integers(5, 60, size=200)
    t = 1.0 + 0.05 * n + rng.normal(0, 0.2, size=200)
    a, _, _ = transcribe.fit_fixed_cost(n, t)
    assert abs(a - 4.0) / 4.0 > 0.5


def test_thread_choice_prefers_fewer_threads_within_tolerance():
    assert transcribe.choose_threads({2: 8.0, 4: 10.0, 6: 10.3}, tol=0.05) == 4
    assert transcribe.choose_threads({2: 8.0, 4: 9.0, 6: 10.3}, tol=0.05) == 6


def _mp3(seconds, rate=16000):
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp3") as out:
        st = out.add_stream("mp3", rate=rate)
        st.codec_context.layout = "mono"
        t = np.arange(int(seconds * rate)) / rate
        x = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        frame_n = 1152
        for i in range(0, len(x), frame_n):
            f = av.AudioFrame.from_ndarray(x[None, i:i + frame_n], format="flt", layout="mono")
            f.sample_rate = rate
            for p in st.encode(f):
                out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    return buf.getvalue()


def _mp3_or_skip(seconds, rate):
    try:
        return _mp3(seconds, rate)
    except (av.error.FFmpegError, ValueError) as e:
        pytest.skip(f"no mp3 encoder in this PyAV build: {e}")


def test_decode_returns_duration_at_whisper_rate():
    x = transcribe.decode(_mp3_or_skip(2.0, 16000))
    assert x.dtype == np.float32 and abs(len(x) / transcribe.SAMPLE_RATE_HZ - 2.0) < 0.1
    assert 0.05 < np.abs(x).max() <= 1.0


def test_decode_resamples_other_rates():
    x = transcribe.decode(_mp3_or_skip(3.0, 44100))
    assert abs(len(x) / transcribe.SAMPLE_RATE_HZ - 3.0) < 0.1


def test_decode_keeps_tone_frequency():
    x = transcribe.decode(_mp3_or_skip(2.0, 44100))
    spec = np.abs(np.fft.rfft(x[4000:28000]))
    f_peak = np.fft.rfftfreq(24000, 1 / transcribe.SAMPLE_RATE_HZ)[spec.argmax()]
    assert abs(f_peak - 440.0) < 5.0
