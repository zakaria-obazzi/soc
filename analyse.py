from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, confusion_matrix, f1_score,
    precision_score, recall_score,
)

from soc import COLUMNS, train_models, split_data

OUT = Path("experiences")
OUT.mkdir(exist_ok=True)
MODELS = ["Random Forest", "XGBoost", "TabPFN"]


def offline(train, validation, test):
    rows = []
    for name, (model, threshold, _) in train_models(train, validation).items():
        scores = model.predict_proba(test[COLUMNS])[:, 1]
        rows.append(pd.DataFrame({
            "model": name,
            "truth": test["truth"].to_numpy(),
            "alert": (scores >= threshold).astype(int),
            "threshold": threshold,
        }))
    return pd.concat(rows, ignore_index=True)


def summarize(data):
    rows = []
    for model in MODELS:
        group = data[data["model"] == model]
        truth, alert = group["truth"], group["alert"]
        tn, fp, fn, tp = confusion_matrix(truth, alert, labels=[0, 1]).ravel()
        rows.append({
            "model": model, "n": len(group),
            "seuil": group["threshold"].iloc[0],
            "VN": tn, "FP": fp, "FN": fn, "VP": tp,
            "precision": precision_score(truth, alert, zero_division=0),
            "rappel": recall_score(truth, alert, zero_division=0),
            "F1": f1_score(truth, alert, zero_division=0),
        })
    return pd.DataFrame(rows).set_index("model")


def draw_matrices(data, label):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    fig.suptitle(label)
    for ax, model in zip(axes, MODELS):
        group = data[data["model"] == model]
        matrix = confusion_matrix(group["truth"], group["alert"], labels=[0, 1])
        ConfusionMatrixDisplay(matrix, display_labels=["Bénin", "Suspect"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set(title=model, xlabel="Prédit", ylabel="Observé")
    fig.savefig(OUT / f"matrices_{label}.png", dpi=180)
    plt.close(fig)


def bars(table, name, ylabel, ylim=None):
    ax = table.plot.bar(rot=0, figsize=(9, 4.5), width=0.72)
    ax.set(ylabel=ylabel, xlabel="", ylim=ylim)
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(ax.figure)


def read_live():
    path = Path("results.jsonl")
    if not path.is_file():
        raise SystemExit("Terminez la démonstration avant de lancer les graphes.")
    data = pd.DataFrame(
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    )
    if len(data) != 144 or data["event_id"].nunique() != 48:
        raise SystemExit("Attendu : 48 événements et 144 décisions.")
    pairs = data.groupby(["event_id", "model"]).size()
    if len(pairs) != 144 or set(data["model"]) != set(MODELS):
        raise SystemExit("Chaque événement doit avoir une décision par modèle.")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hors-ligne", action="store_true")
    args = parser.parse_args()
    if args.hors_ligne:
        train, validation, test = split_data()
        data = offline(train, validation, test)
        table = summarize(data)
        print(table.round(3).to_string())
        table.to_csv(OUT / "metriques_hors_ligne.csv", float_format="%.5f")
        draw_matrices(data, "A_hors_ligne")
        bars(
            table[["precision", "rappel", "F1"]],
            "metriques_hors_ligne", "Score", (0, 1.05)
        )
        print(f"Tableau et graphiques enregistrés dans {OUT}/")
        return

    live = read_live()
    train, validation, test = split_data()
    experiments = {
        "A_hors_ligne": offline(train, validation, test),
        "B_direct": live,
    }
    summaries = {}
    for label, data in experiments.items():
        draw_matrices(data, label)
        summaries[label] = summarize(data)
        print(f"\n{label}\n{summaries[label].round(3).to_string()}")

    all_results = pd.concat(summaries, names=["experience", "model"])
    all_results.to_csv(OUT / "comparaison.csv", float_format="%.5f")
    bars(all_results["F1"].unstack("experience"), "comparaison_f1", "F1", (0, 1.05))

    counts = (
        live.assign(erreur=live["truth"].ne(live["alert"]).astype(int))
        .groupby(["profile", "model"])["erreur"].sum().unstack()
        .reindex(columns=MODELS)
    )
    counts.to_csv(OUT / "erreurs_par_profil.csv")
    bars(counts, "erreurs_par_profil", "Fenêtres mal classées")

    latency = live.groupby("model")["inference_ms"].agg(
        mediane="median", p95=lambda values: values.quantile(0.95)
    ).reindex(MODELS)
    latency.to_csv(OUT / "latence_direct.csv", float_format="%.2f")
    bars(latency, "latence_direct", "Temps d’inférence en ms")
    print(f"\nRapports et graphes enregistrés dans {OUT}/")


if __name__ == "__main__":
    main()
