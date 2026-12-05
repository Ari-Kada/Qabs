
import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras


def load(feat, split):
    X = np.load(Path(feat) / f"{split}_X.npy").astype(np.float32)[..., None]
    y = np.load(Path(feat) / f"{split}_y.npy")
    return X, y


def stats(y, p, thr):
    pred = p >= thr
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    tn = np.sum(~pred & (y == 0))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, fpr, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--model", default="model/fire.keras")
    ap.add_argument("--config", default="model/config.json")
    ap.add_argument("--max-fpr", type=float, default=None,
                    help="pick the lowest threshold whose VAL false-alarm rate is <= this")
    ap.add_argument("--write", action="store_true", help="save the pick to config.json")
    args = ap.parse_args()

    model = keras.models.load_model(args.model)
    Xv, yv = load(args.features, "val")
    Xt, yt = load(args.features, "test")
    pv = model.predict(Xv, batch_size=256, verbose=0)[:, 0]
    pt = model.predict(Xt, batch_size=256, verbose=0)[:, 0]

    cfg = json.load(open(args.config))
    print(f"current threshold in config: {cfg['threshold']:.4f}\n")

    print("        |------ VAL ------|     |------ TEST -----|")
    print(" thr    prec  rec  falarm      prec  rec  falarm")
    for thr in (0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        a = stats(yv, pv, thr)
        b = stats(yt, pt, thr)
        print(f"{thr:6.3f}  {a[0]:.2f}  {a[1]:.2f}  {a[2]:.2f}       {b[0]:.2f}  {b[1]:.2f}  {b[2]:.2f}")

    grid = np.unique(np.concatenate([np.linspace(0.001, 0.1, 100),
                                     np.linspace(0.1, 0.99, 90)]))
    if args.max_fpr is not None:
        ok = [t for t in grid if stats(yv, pv, t)[2] <= args.max_fpr]
        best = float(ok[0]) if ok else float(grid[-1])
        how = f"lowest threshold with val false-alarm rate <= {args.max_fpr}"
    else:
        best = float(grid[np.argmax([stats(yv, pv, t)[3] for t in grid])])
        how = "best F1 on val"

    a = stats(yv, pv, best)
    b = stats(yt, pt, best)
    print(f"\nPick ({how}): threshold = {best:.3f}")
    print(f"  val : precision {a[0]:.2f} recall {a[1]:.2f} false-alarm {a[2]:.2f}")
    print(f"  test: precision {b[0]:.2f} recall {b[1]:.2f} false-alarm {b[2]:.2f}")

    if args.write:
        cfg["threshold"] = best
        json.dump(cfg, open(args.config, "w"), indent=2)
        print(f"Saved to {args.config}")


if __name__ == "__main__":
    main()