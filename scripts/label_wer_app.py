from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "interim" / "wer_audio"
HAND = ROOT / "data" / "interim" / "wer_hand.csv"
COLUMNS = ["wid", "text", "unintelligible", "saved_utc"]

CONVENTIONS = """
- Write every word you hear, in order, as you hear it.
- British spelling (tyres). Contractions as spoken (we're, don't).
- Numbers as digits: 25, 1.5, P2, lap 30.
- Names as best you can; a guess is fine.
- Leave out um, uh, er and similar sounds.
- A word you cannot make out: [inaudible].
- Tick *unintelligible* only if you cannot make out most of the clip.
- Replay as often as you like. Do not look anything up.
"""


def load():
    if HAND.exists():
        h = pd.read_csv(HAND, dtype={"text": str}, keep_default_na=False)
        return {r["wid"]: r for r in h.to_dict("records")}
    return {}


def save(rows):
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["wid"]), columns=COLUMNS)
    tmp = HAND.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(HAND)


st.set_page_config(page_title="Clip transcription", layout="centered")
st.sidebar.markdown("### Conventions" + CONVENTIONS)
clip_set = st.sidebar.radio("Clip set", ["main", "reserve"], index=0)
ids = sorted(p.stem for p in AUDIO.glob(("W" if clip_set == "main" else "R") + "*.mp3"))
if not ids:
    st.error("No clips found. Run the sample script first.")
    st.stop()

rows = load()
done = [i for i in ids if i in rows]
key = f"pos_{clip_set}"
if key not in st.session_state:
    todo = [k for k, i in enumerate(ids) if i not in rows]
    st.session_state[key] = todo[0] if todo else 0
pos = st.session_state[key]
wid = ids[pos]

st.progress(len(done) / len(ids), text=f"{len(done)} of {len(ids)} saved")
st.subheader(f"Clip {pos + 1} of {len(ids)}")
st.audio((AUDIO / f"{wid}.mp3").read_bytes(), format="audio/mpeg")
prev = rows.get(wid, {})
text = st.text_area("Transcript", value=prev.get("text", ""), key=f"text_{wid}", height=120)
unint = st.checkbox("Unintelligible", value=str(prev.get("unintelligible", "")) == "True",
                    key=f"un_{wid}")

c1, c2, c3 = st.columns(3)
if c1.button("Previous", disabled=pos == 0):
    st.session_state[key] = pos - 1
    st.rerun()
if c2.button("Save and next", type="primary"):
    rows[wid] = {"wid": wid, "text": text.strip(), "unintelligible": bool(unint),
                 "saved_utc": datetime.now(timezone.utc).isoformat()}
    save(rows)
    st.session_state[key] = min(pos + 1, len(ids) - 1)
    st.rerun()
if c3.button("Next", disabled=pos == len(ids) - 1):
    st.session_state[key] = pos + 1
    st.rerun()
if wid in rows:
    st.caption("Saved. Editing and saving again replaces the earlier entry.")
