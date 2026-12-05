
import argparse
import json
from pathlib import Path
import numpy as np
import librosa
from tqdm import tqdm

from common import SR, WIN, logmel

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
HOP = {"train": SR // 2, "val": SR, "test": SR}   # 50% overlap only for train


def list_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXT)


def assign_splits(files, rng):
    """Greedy assignment of whole files to splits, balanced by duration."""
    durs = [librosa.get_duration(path=str(f)) for f in files]
    total = sum(durs)
    target = {s: total * r for s, r in SPLITS.items()}
    got = {s: 0.0 for s in SPLITS}
    out = {}
    order = sorted(range(len(files)), key=lambda i: (-durs[i], rng.random()))
    for i in order:
        s = max(SPLITS, key=lambda k: target[k] - got[k])
        out[files[i]] = s
        got[s] += durs[i]
    return out, got


def synth_window(rng):
    """Silence / white noise / brown noise / 50 Hz hum, at random low levels."""
    kind = int(rng.integers(0, 4))
    n = WIN
    if kind == 0:
        return np.zeros(n, np.float32)
    level = 10 ** (rng.uniform(-75, -35) / 20)
    if kind == 1:
        y = rng.standard_normal(n)
    elif kind == 2:
        y = np.cumsum(rng.standard_normal(n))
        y -= np.linspace(y[0], y[-1], n)
    else:
        t = np.arange(n) / SR
        y = (np.sin(2 * np.pi * 50 * t + rng.uniform(0, 6.28))
             + 0.5 * np.sin(2 * np.pi * 100 * t)
             + 0.3 * rng.standard_normal(n))
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * level
    return y.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-dir", default=r"C:\PlatformIO\Projects\QABs_dataset\TARGET")
    ap.add_argument("--neg-dir", default=r"C:\PlatformIO\Projects\QABs_dataset\NEGATIVE")
    ap.add_argument("--out", default="features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-rms", type=float, default=0.002,
                    help="drop near-silent windows from POSITIVE files (-54 dBFS)")
    ap.add_argument("--synth-ratio", type=float, default=0.05,
                    help="synthetic negatives as a fraction of real negatives")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(__file__).parent / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    store = {s: {"X": [], "y": [], "src": []} for s in SPLITS}
    manifest = {}

    for label, folder in ((1, args.pos_dir), (0, args.neg_dir)):
        files = list_files(folder)
        if not files:
            raise SystemExit(f"No audio files found in {folder}")
        assignment, got = assign_splits(files, rng)
        name = "fire" if label else "negatives"
        print(f"\n{name}: {len(files)} files")
        for s in SPLITS:
            n = sum(1 for v in assignment.values() if v == s)
            print(f"  {s:5s}: {n:3d} files, {got[s] / 3600:.2f} h")
            if n == 0:
                print(f"  WARNING: no {name} file landed in {s}. Add more separate recordings.")
        manifest[name] = {str(f): s for f, s in assignment.items()}

        for f, split in tqdm(assignment.items(), desc=f"features ({name})"):
            y, _ = librosa.load(str(f), sr=SR, mono=True)
            for st in range(0, len(y) - WIN + 1, HOP[split]):
                w = y[st:st + WIN]
                if label == 1 and np.sqrt(np.mean(w ** 2)) < args.min_rms:
                    continue
                store[split]["X"].append(logmel(w).astype(np.float16))
                store[split]["y"].append(label)
                store[split]["src"].append(f.name)

    # synthetic negatives
    for s in SPLITS:
        n_neg = sum(1 for v in store[s]["y"] if v == 0)
        for _ in range(int(args.synth_ratio * n_neg)):
            store[s]["X"].append(logmel(synth_window(rng)).astype(np.float16))
            store[s]["y"].append(0)
            store[s]["src"].append("synthetic")

    print("\nWindows per split:")
    for s in SPLITS:
        X = np.stack(store[s]["X"])
        y = np.array(store[s]["y"], dtype=np.uint8)
        np.save(out_dir / f"{s}_X.npy", X)
        np.save(out_dir / f"{s}_y.npy", y)
        np.save(out_dir / f"{s}_src.npy", np.array(store[s]["src"]))
        print(f"  {s:5s}: {len(y):6d} windows | fire {int(y.sum()):6d} | other {int((y == 0).sum()):6d}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved to {out_dir}/")
    print(f"\nSaved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
