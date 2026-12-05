
import argparse
import json

import numpy as np
import librosa
from tensorflow import keras

from common import SR, WIN, logmel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="model/fire.keras")
    ap.add_argument("--config", default="model/config.json")
    ap.add_argument("--hop", type=float, default=0.25, help="seconds between windows")
    ap.add_argument("--smooth", type=int, default=3, help="moving-average windows")
    args = ap.parse_args()

    thr = json.load(open(args.config))["threshold"]
    model = keras.models.load_model(args.model)

    y, _ = librosa.load(args.audio, sr=SR, mono=True)
    hop = int(args.hop * SR)
    starts = list(range(0, max(1, len(y) - WIN + 1), hop))
    X = np.stack([logmel(y[s:s + WIN]) for s in starts])[..., None]
    p = model.predict(X, batch_size=128, verbose=0)[:, 0]
    ps = np.convolve(p, np.ones(args.smooth) / args.smooth, mode="same")

    print(f"threshold = {thr:.3f} | windows = {len(p)}")
    for s, a, b in zip(starts, p, ps):
        t = s / SR
        bar = "#" * int(b * 30)
        flag = "FIRE" if b >= thr else "    "
        print(f"{t:7.2f}s  raw {a:.2f}  smooth {b:.2f}  {flag} {bar}")

    # merge contiguous detections into segments
    print("\nDetected segments:")
    on = ps >= thr
    i, found = 0, False
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            print(f"  {starts[i] / SR:.2f}s -> {(starts[j] + WIN) / SR:.2f}s")
            found = True
            i = j + 1
        else:
            i += 1
    if not found:
        print("  none")


if __name__ == "__main__":
    main()
