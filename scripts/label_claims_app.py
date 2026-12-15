from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "interim" / "claims_audio"
LABELS = ROOT / "data" / "interim" / "claims_labels.csv"
CATS = ["PIT_NOW", "PIT_FUTURE", "STAY_OUT", "TYRE_NEG", "TYRE_POS", "ENERGY", "CODE"]
SPEAKERS = ["driver", "engineer", "both", "unclear"]
COLUMNS = ["lid", "unintelligible"] + CATS + ["speakers", "saved_utc"]

CONVENTIONS = """
Label what is **said** about **this car**, from the audio only. Tick every category that applies.

- **PIT_NOW**: the car stops at the end of this lap ("box box", "box this lap", "box now", "box for hards", "pit end of this lap"); a bare instruction "box" counts here.
- **PIT_FUTURE**: a stop for this car is stated for a later lap or with no lap given ("box next lap", "we'll box in two laps", "we're going to pit", "prepare to box", "box opposite").
- **STAY_OUT**: an explicit no-stop or later stop ("stay out", "don't box", "box cancelled", "we're extending").
- **TYRE_NEG**: a complaint about tyres or grip ("tyres are gone", "no grip", "graining", "no rears", "fronts are overheating", "losing the rear").
- **TYRE_POS**: tyres or grip described as fine ("tyres feel good", "can go longer", "grip is okay").
- **ENERGY**: battery, deployment, harvesting, clipping, boost, overtake mode, lift and coast, energy.
- **CODE**: a named plan, strategy or mode whose meaning is not given in the clip ("plan B", "strat 5", "mode 7"). "Plan B" is CODE, not PIT_FUTURE.

Rules
- A question is not a claim ("box?", "should we stop?"); a reply that answers it is.
- Statements about another car ("Verstappen has boxed") are not claims.
- The last instruction wins: "box box ... no, stay out" is STAY_OUT only.
- If a word is unclear, label only what you are sure of.
- Tick *unintelligible* only if you cannot make out most of the clip; then tick nothing else.
- For each ticked category, pick who said it.
- Replay as often as you like. Do not look anything up.
"""


def load():
    if LABELS.exists():
        h = pd.read_csv(LABELS, dtype={"speakers": str}, keep_default_na=False)
        return {r["lid"]: r for r in h.to_dict("records")}
    return {}


def save(rows):
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["lid"]), columns=COLUMNS)
    tmp = LABELS.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(LABELS)


def _spk(prev):
    return dict(p.split(":") for p in str(prev.get("speakers", "")).split(";") if ":" in p)


st.set_page_config(page_title="Clip labelling", layout="centered")
st.sidebar.markdown("### Conventions" + CONVENTIONS)
clip_set = st.sidebar.radio("Clip set", ["main", "reserve"], index=0)
ids = sorted(p.stem for p in AUDIO.glob(("L" if clip_set == "main" else "S") + "*.mp3"))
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
lid = ids[pos]

st.progress(len(done) / len(ids), text=f"{len(done)} of {len(ids)} saved")
st.subheader(f"Clip {pos + 1} of {len(ids)}")
st.audio((AUDIO / f"{lid}.mp3").read_bytes(), format="audio/mpeg")
prev = rows.get(lid, {})
spk_prev = _spk(prev)
unint = st.checkbox("Unintelligible", value=str(prev.get("unintelligible", "")) == "True", key=f"un_{lid}")
ticks, spk = {}, {}
for c in CATS:
    col1, col2 = st.columns([1, 1])
    ticks[c] = col1.checkbox(c, value=str(prev.get(c, "")) == "True", key=f"{c}_{lid}", disabled=unint)
    if ticks[c] and not unint:
        spk[c] = col2.selectbox("said by", SPEAKERS, key=f"s_{c}_{lid}", label_visibility="collapsed",
                                index=SPEAKERS.index(spk_prev.get(c, "unclear")))

c1, c2, c3 = st.columns(3)
if c1.button("Previous", disabled=pos == 0):
    st.session_state[key] = pos - 1
    st.rerun()
if c2.button("Save and next", type="primary"):
    rows[lid] = {"lid": lid, "unintelligible": bool(unint),
                 **{c: bool(ticks[c] and not unint) for c in CATS},
                 "speakers": ";".join(f"{c}:{spk[c]}" for c in CATS if c in spk),
                 "saved_utc": datetime.now(timezone.utc).isoformat()}
    save(rows)
    st.session_state[key] = min(pos + 1, len(ids) - 1)
    st.rerun()
if c3.button("Next", disabled=pos == len(ids) - 1):
    st.session_state[key] = pos + 1
    st.rerun()
if lid in rows:
    st.caption("Saved. Editing and saving again replaces the earlier entry.")
