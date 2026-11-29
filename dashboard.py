import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.title("Mini-SOC IA")


@st.fragment(run_every="2s")
def dashboard():
    path = Path("results.jsonl")
    if not path.exists():
        st.info("En attente du service SOC.")
        return
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    rows = [json.loads(line) for line in lines if line.endswith("\n")]
    if not rows:
        st.info("En attente des événements Kali.")
        return
    data = pd.DataFrame(rows)
    data["VP"] = (data["truth"] == 1) & (data["alert"] == 1)
    data["FP"] = (data["truth"] == 0) & (data["alert"] == 1)
    data["FN"] = (data["truth"] == 1) & (data["alert"] == 0)
    summary = data.groupby("model").agg(
        décisions=("event_id", "count"),
        VP=("VP", "sum"),
        FP=("FP", "sum"),
        FN=("FN", "sum"),
        latence_médiane_ms=("inference_ms", "median"),
    )
    denominator = 2 * summary["VP"] + summary["FP"] + summary["FN"]
    summary["F1"] = (
        2 * summary["VP"] / denominator.where(denominator > 0)
    ).round(3)
    st.dataframe(summary)
    profile = st.selectbox(
        "Profil à examiner", ["Tous", *sorted(data.profile.unique())]
    )
    selected = data if profile == "Tous" else data[data["profile"] == profile]
    st.dataframe(selected.tail(30).iloc[::-1], hide_index=True)


dashboard()
