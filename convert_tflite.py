
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/fire.keras")
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="model")
    args = ap.parse_args()

    out = Path(args.out)
    model = keras.models.load_model(args.model)
    Xtr = np.load(Path(args.features) / "train_X.npy")
    rng = np.random.default_rng(0)

    def rep():
        for i in rng.choice(len(Xtr), size=min(500, len(Xtr)), replace=False):
            yield [Xtr[i].astype(np.float32)[None, :, :, None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tflite = conv.convert()

    tfl_path = out / "fire_int8.tflite"
    tfl_path.write_bytes(tflite)
    print(f"Model size: {len(tflite) / 1024:.1f} KB -> {tfl_path}")

    # quick check: quantized vs float on a test subset
    interp = tf.lite.Interpreter(model_content=tflite)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outd = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = outd["quantization"]

    Xte = np.load(Path(args.features) / "test_X.npy")
    yte = np.load(Path(args.features) / "test_y.npy")
    idx = rng.choice(len(Xte), size=min(3000, len(Xte)), replace=False)

    pq = []
    for i in idx:
        q = np.clip(np.round(Xte[i].astype(np.float32) / in_scale + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q[None, :, :, None])
        interp.invoke()
        o = interp.get_tensor(outd["index"])[0, 0]
        pq.append((float(o) - out_zp) * out_scale)
    pf = model.predict(Xte[idx].astype(np.float32)[..., None], verbose=0)[:, 0]
    print(f"Test AUC float: {roc_auc_score(yte[idx], pf):.4f} | int8: {roc_auc_score(yte[idx], pq):.4f}")

    # C header
    hdr = out / "fire_model.h"
    with open(hdr, "w") as f:
        f.write("// Auto-generated. int8 input/output.\n")
        f.write(f"#define FIRE_IN_SCALE {in_scale:.9g}f\n#define FIRE_IN_ZERO_POINT {int(in_zp)}\n")
        f.write(f"#define FIRE_OUT_SCALE {out_scale:.9g}f\n#define FIRE_OUT_ZERO_POINT {int(out_zp)}\n\n")
        f.write("alignas(16) const unsigned char fire_model[] = {\n")
        for i in range(0, len(tflite), 12):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in tflite[i:i + 12]) + ",\n")
        f.write("};\n")
        f.write(f"const unsigned int fire_model_len = {len(tflite)};\n")
    print(f"C header -> {hdr}")


if __name__ == "__main__":
    main()
