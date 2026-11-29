import argparse
import csv
import json
import random
import sys
import time
import uuid

FEATURES = ("connections", "ports", "auth_failures", "out_kb")

# Moyennes des quatre variables, puis vérité terrain.
PROFILES = {
    "normal": ((12, 3, 1, 150), 0),
    "inventaire": ((32, 16, 1, 110), 0),
    "erreur_login": ((15, 2, 7, 95), 0),
    "sauvegarde": ((16, 3, 1, 2600), 0),
    "reco": ((42, 23, 1, 100), 1),
    "auth": ((26, 2, 12, 90), 1),
    "transfert": ((11, 2, 1, 3400), 1),
}

NOISE = (8, 5, 3, 500)


def event(rng, profile, session, shift):
    means, truth = PROFILES[profile]
    values = [
        max(0, round(rng.gauss(mean + shift * spread, spread)))
        for mean, spread in zip(means, NOISE)
    ]
    values[1] = min(values[1], values[0])
    return {
        "session": session,
        "profile": profile,
        "truth": truth,
        **dict(zip(FEATURES, values)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dataset", "live"])
    parser.add_argument("profile", nargs="?", choices=PROFILES, default="normal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    if args.mode == "dataset":
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=["session", "profile", "truth", *FEATURES],
            lineterminator="\n",
        )
        writer.writeheader()
        for session in range(40):
            shift = rng.uniform(-0.6, 0.6)
            for profile in PROFILES:
                for _ in range(3):
                    writer.writerow(event(rng, profile, session, shift))
        return

    session = uuid.uuid4().hex[:12]
    shift = rng.uniform(-0.8, 0.8)
    for index in range(args.count):
        row = event(rng, args.profile, session, shift)
        row["event_id"] = f"{session}-{index + 1}"
        row["sent_epoch"] = time.time()
        print(json.dumps(row), flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
