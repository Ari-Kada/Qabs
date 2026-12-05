
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tensorflow import keras


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--features", default="features")
    ap.add_argument("--model", default="model/fire.keras")
    ap.add_argument("--config", default="model/config.json")
    args = ap.parse_args()

    thr = json.load(open(args.config))["threshold"]
    model = keras.models.load_model(args.model)
    f = Path(args.features)
    X = np.load(f / f"{args.split}_X.npy").astype(np.float32)[..., None]
    y = np.load(f / f"{args.split}_y.npy")
    src = np.load(f / f"{args.split}_src.npy")

    p = model.predict(X, batch_size=256, verbose=0)[:, 0]
    pred = (p >= thr).astype(int)

    rows = defaultdict(list)
    for s, yy, pp, pr in zip(src, y, p, pred):
        rows[(str(s), int(yy))].append((pp, pr != yy))

    out = []
    for (s, yy), v in rows.items():
        probs = np.array([a for a, _ in v])
        err = np.mean([b for _, b in v])
        out.append((err, s, yy, len(v), probs.mean()))
    out.sort(reverse=True)

    print(f"threshold = {thr:.3f} | split = {args.split}\n")
    print(f"{'error%':>7} {'class':>6} {'windows':>8} {'mean p(fire)':>13}  file")
    for err, s, yy, n, mp in out:
        print(f"{err * 100:6.1f}% {'fire' if yy else 'other':>6} {n:8d} {mp:13.2f}  {s[:70]}")


if __name__ == "__main__":
    main()