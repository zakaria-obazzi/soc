import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from events import FEATURES

COLUMNS = list(FEATURES)


def split_data():
    data = pd.read_csv("training.csv")
    sessions = np.random.default_rng(12).permutation(data["session"].unique())
    groups = (sessions[:24], sessions[24:32], sessions[32:])
    return [data[data["session"].isin(group)] for group in groups]


def train_models(train, validation):
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42, n_jobs=2
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            eval_metric="logloss", random_state=42, n_jobs=2
        ),
        "TabPFN": TabPFNClassifier(device="cpu", random_state=42),
    }
    fitted = {}
    for name, model in candidates.items():
        print(f"Préparation de {name}...", flush=True)
        start = time.perf_counter()
        model.fit(train[COLUMNS], train["truth"])
        scores = model.predict_proba(validation[COLUMNS])[:, 1]
        preparation = time.perf_counter() - start
        threshold = max(
            (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
            key=lambda t: f1_score(
                validation["truth"], scores >= t, zero_division=0
            ),
        )
        fitted[name] = model, threshold, preparation
    return fitted


def evaluate(models, test):
    truth = test["truth"]
    inputs = test[COLUMNS]
    for name, (model, threshold, preparation) in models.items():
        start = time.perf_counter()
        scores = model.predict_proba(inputs)[:, 1]
        ms_per_row = 1000 * (time.perf_counter() - start) / len(test)
        predicted = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(
            truth, predicted, labels=[0, 1]
        ).ravel()
        print(
            f"{name} | seuil={threshold:.1f} "
            f"| précision={precision_score(truth, predicted, zero_division=0):.3f} "
            f"| rappel={recall_score(truth, predicted, zero_division=0):.3f} "
            f"| F1={f1_score(truth, predicted, zero_division=0):.3f} "
            f"| VN={tn} FP={fp} FN={fn} VP={tp} "
            f"| préparation_s={preparation:.2f} "
            f"| ms_par_ligne_en_lot={ms_per_row:.3f}"
        )


def serve(models):
    inbox = Path("inbox.jsonl")
    inbox.touch(exist_ok=True)
    with inbox.open(encoding="utf-8") as source, open(
        "results.jsonl", "a", encoding="utf-8"
    ) as output:
        print("SOC PRÊT — en attente des événements", flush=True)
        while True:
            position = source.tell()
            line = source.readline()
            if not line.endswith("\n"):
                source.seek(position)
                time.sleep(0.2)
                continue
            try:
                event = json.loads(line)
                inputs = pd.DataFrame(
                    [{column: event[column] for column in COLUMNS}]
                )
            except (json.JSONDecodeError, KeyError) as error:
                print(f"Événement ignoré : {error}", flush=True)
                continue
            batch = []
            for name, (model, threshold, _) in models.items():
                start = time.perf_counter()
                score = float(model.predict_proba(inputs)[0, 1])
                latency = 1000 * (time.perf_counter() - start)
                batch.append({
                    **event,
                    "model": name,
                    "score": round(score, 4),
                    "threshold": threshold,
                    "alert": int(score >= threshold),
                    "inference_ms": round(latency, 2),
                })
            output.write("".join(json.dumps(row) + "\n" for row in batch))
            output.flush()
            print(f"{event['event_id']} · 3 décisions enregistrées", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["evaluate", "serve"])
    args = parser.parse_args()
    train, validation, test = split_data()
    print(
        f"Entraînement={len(train)} | validation={len(validation)} "
        f"| test={len(test)}",
        flush=True,
    )
    models = train_models(train, validation)
    if args.mode == "evaluate":
        evaluate(models, test)
    else:
        serve(models)
