
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

from common import (N_FRAMES, N_MELS, SR, WIN, N_FFT, HOP, FMIN, FMAX,
                    DB_MIN, DB_MAX)


def load(feat_dir, split):
    X = np.load(Path(feat_dir) / f"{split}_X.npy")[..., None]   # float16
    y = np.load(Path(feat_dir) / f"{split}_y.npy").astype(np.float32)
    return X, y


def build_model():
    inp = keras.Input((N_FRAMES, N_MELS, 1))
    x = inp
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out)


def spec_mask(x, max_t=6, max_f=5):
    T, F = N_FRAMES, N_MELS
    t0 = tf.random.uniform([], 0, T - max_t, dtype=tf.int32)
    tw = tf.random.uniform([], 0, max_t, dtype=tf.int32)
    f0 = tf.random.uniform([], 0, F - max_f, dtype=tf.int32)
    fw = tf.random.uniform([], 0, max_f, dtype=tf.int32)
    t_idx = tf.range(T)[:, None, None]
    f_idx = tf.range(F)[None, :, None]
    m = tf.logical_or(tf.logical_and(t_idx >= t0, t_idx < t0 + tw),
                      tf.logical_and(f_idx >= f0, f_idx < f0 + fw))
    return tf.where(m, tf.reduce_mean(x), x)


def augment(x, y):
    x = tf.cast(x, tf.float32)
    gain_db = tf.random.uniform([], -12.0, 12.0)
    x = tf.clip_by_value(x + gain_db / (DB_MAX - DB_MIN), 0.0, 1.0)
    x = tf.roll(x, tf.random.uniform([], -6, 7, dtype=tf.int32), axis=0)
    x = spec_mask(x)
    return x, y


def make_ds(X, y, train, batch):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if train:
        ds = ds.shuffle(8192).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b))
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def predict(model, X, batch=256):
    return model.predict(make_ds(X, np.zeros(len(X), np.float32), False, batch),
                         verbose=0)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="model")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--target-recall", type=float, default=0.95)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    Xtr, ytr = load(args.features, "train")
    Xva, yva = load(args.features, "val")
    Xte, yte = load(args.features, "test")
    print(f"train {len(ytr)} | val {len(yva)} | test {len(yte)}")

    n = len(ytr)
    n_pos = float(ytr.sum())
    n_neg = n - n_pos
    class_weight = {0: n / (2 * n_neg), 1: n / (2 * n_pos)}
    print("class weights:", class_weight)

    model = build_model()
    model.summary()
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="prec"),
                 keras.metrics.Recall(name="rec")],
    )
    cbs = [
        keras.callbacks.ModelCheckpoint(out / "fire.keras", monitor="val_auc",
                                        mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=8,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max",
                                          factor=0.5, patience=3),
    ]
    model.fit(make_ds(Xtr, ytr, True, args.batch),
              validation_data=make_ds(Xva, yva, False, args.batch),
              epochs=args.epochs, class_weight=class_weight, callbacks=cbs)

    # threshold from VALIDATION set: best precision with recall >= target
    pv = predict(model, Xva)
    p, r, t = precision_recall_curve(yva, pv)
    ok = np.where(r[:-1] >= args.target_recall)[0]
    thr = float(t[ok[np.argmax(p[:-1][ok])]]) if len(ok) else 0.5
    print(f"\nChosen threshold: {thr:.3f}")

    # final TEST report
    pt = predict(model, Xte)
    pred = (pt >= thr).astype(int)
    print("\n=== TEST (never seen, different source files) ===")
    print("ROC AUC:", round(roc_auc_score(yte, pt), 4))
    print(confusion_matrix(yte, pred))
    print(classification_report(yte, pred, target_names=["other", "fire"], digits=3))

    cfg = dict(threshold=thr, sr=SR, win=WIN, n_fft=N_FFT, hop=HOP,
               n_mels=N_MELS, fmin=FMIN, fmax=FMAX, db_min=DB_MIN, db_max=DB_MAX,
               n_frames=N_FRAMES)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    model.save(out / "fire.keras")
    print(f"Saved {out / 'fire.keras'} and {out / 'config.json'}")


if __name__ == "__main__":
    main()
