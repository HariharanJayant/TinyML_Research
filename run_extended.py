"""
Extended measurements for the revised manuscript. Uses the functions in run_experiment.py unchanged.

  python run_extended.py sweep <h1> <h2>   train one 3-h1-h2-1 network with 5 seeds, convert and measure it
  python run_extended.py sizes             file size against network size (random weights and biases, no training)
  python run_extended.py single            161-parameter model: per-layer sparsity, inactive units, per-tensor INT8
  python run_extended.py latency           repeated, interleaved x86 latency runs (each in a fresh process)
  python run_extended.py latency_sweep     x86 latency for every network size (run after all sweeps)
  python run_extended.py merge             collect everything in results_extended.json

Run run_experiment.py first: it writes baseline.tflite, int8.tflite and pruned.tflite (seed 42).
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import glob, json, random, statistics, subprocess, sys
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import run_experiment as R

OUT = R.OUT
FALLBACKS = []   # files XNNPACK refuses (it rejects some very small requantization scales) run on the built-in kernels


def _interp_with_fallback(blob, _orig=R.make_interp):
    try:
        return _orig(blob)
    except RuntimeError as e:
        FALLBACKS.append(str(e))
        it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=
                                 tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        return it


R.make_interp = _interp_with_fallback
PARTS = os.path.join(OUT, "extended"); os.makedirs(PARTS, exist_ok=True)
SEEDS = (42, 43, 44, 45, 46)
SWEEP = [(6, 4), (12, 8), (24, 16), (48, 32), (96, 64)]


def dump(name, obj):
    with open(os.path.join(PARTS, name + ".json"), "w") as f:
        json.dump(obj, f, indent=2)


def builder(h1, h2):
    def build():
        m = tf.keras.Sequential([tf.keras.layers.Input(shape=(3,)),
                                 tf.keras.layers.Dense(h1, activation="relu"),
                                 tf.keras.layers.Dense(h2, activation="relu"),
                                 tf.keras.layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return m
    return build


def int8_per_tensor(model, calib):
    """Same as to_int8_tflite, but one scale per weight matrix instead of one per output neuron."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(len(calib)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = conv.inference_output_type = tf.int8
    conv._experimental_disable_per_channel_quantization_for_dense_layers = True
    return conv.convert()


def tensor_report(blob):
    """Constant tensors of a .tflite file: shape, stored bytes, zeros and number of quantization scales."""
    it = R.make_interp(blob)
    used = {i for op in it._get_ops_details() for i in op["inputs"]}
    made = {i for op in it._get_ops_details() for i in op["outputs"]}
    inp = {d["index"] for d in it.get_input_details()}
    rows = []
    for d in it.get_tensor_details():
        if d["index"] in used and d["index"] not in made and d["index"] not in inp:
            v = it.get_tensor(d["index"])
            rows.append({"name": d["name"], "shape": [int(s) for s in d["shape"]], "dtype": d["dtype"].__name__,
                         "bytes": int(v.nbytes), "values": int(v.size), "zeros": int((v == 0).sum()),
                         "n_scales": int(len(d["quantization_parameters"]["scales"]))})
    return rows


def sweep(h1, h2):
    data = R.make_data()
    R.build_mlp = builder(h1, h2)
    runs = []
    for s in SEEDS:
        first = s == SEEDS[0]
        keep = R.OUT
        R.OUT = os.path.join(PARTS, f"{h1}x{h2}"); os.makedirs(R.OUT, exist_ok=True)
        runs.append(R.run_nn(s, *data, save=first))
        runs[-1]["xnnpack_fallback"] = bool(FALLBACKS); FALLBACKS.clear()
        R.OUT = keep
    dump(f"sweep_{h1}x{h2}", {"h1": h1, "h2": h2, "runs": runs})


def sizes():
    Xtr = R.make_data()[0]
    rows = []
    for k in list(range(1, 17)) + [20, 24, 32]:
        h1, h2 = 3 * k, 2 * k
        tf.keras.backend.clear_session()  # same layer names, so same name strings, in every file
        tf.keras.utils.set_random_seed(42)
        m = builder(h1, h2)()
        # non-zero biases: the converter removes all-zero bias tensors, which a trained network does not have
        m.set_weights([w if w.ndim == 2 else np.random.normal(0, 0.5, w.shape).astype(np.float32) for w in m.get_weights()])
        f, q, qt = R.to_float_tflite(m), R.to_int8_tflite(m, Xtr[:100]), int8_per_tensor(m, Xtr[:100])
        rows.append({"h1": h1, "h2": h2, "params": int(m.count_params()), "float": len(f), "int8": len(q),
                     "int8_per_tensor": len(qt)})
        print(rows[-1], flush=True)
    dump("sizes", rows)


def single():
    Xtr, Xva, Xte, ytr, yva, yte = R.make_data()
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    m = R.build_mlp()
    m.fit(Xtr, ytr, epochs=R.EPOCHS, batch_size=R.BATCH, validation_data=(Xva, yva), verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=R.PATIENCE, restore_best_weights=True)])
    base = R.to_float_tflite(m)
    same = base == open(os.path.join(OUT, "baseline.tflite"), "rb").read()
    acts = tf.keras.Model(m.inputs, [l.output for l in m.layers if hasattr(l, "kernel")]).predict(np.r_[Xtr, Xva, Xte], verbose=0)
    pt = int8_per_tensor(m, Xtr[:100])
    open(os.path.join(OUT, "int8_per_tensor.tflite"), "wb").write(pt)
    files = {k: open(os.path.join(OUT, k + ".tflite"), "rb").read() for k in
             ("baseline", "int8", "int8_per_tensor", "pruned", "pruned_unstripped")}
    dump("single", {
        "same_file_as_run_experiment": bool(same),
        "inactive_hidden_units": [int((a.max(axis=0) <= 0).sum()) for a in acts[:2]],
        "per_tensor": {"size": len(pt), "gzip": R.gz_size(pt), "acc": R.tflite_accuracy(pt, Xte, yte),
                       "arena": R.tflm_arena_bytes(os.path.join(OUT, "int8_per_tensor.tflite"))},
        "always_majority_acc": float(max(np.mean(yte), 1 - np.mean(yte))),
        "tensors": {k: tensor_report(files[k]) for k in ("baseline", "int8", "int8_per_tensor", "pruned")}})


LAT_CHILD = r"""
import sys, json, run_experiment as R, tensorflow as tf
ks = sys.argv[1].split(','); mode = sys.argv[2]
if mode == 'noxnn':
    def mk(blob):
        it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors(); return it
    R.make_interp = mk
x = R.make_data()[2][0]
print('OUT' + json.dumps({k: R.tflite_latency_ns(open(k + '.tflite', 'rb').read(), x) for k in ks}))
"""


def latency_sweep(n=15):
    """Baseline and INT8 latency for every network size, order shuffled, one fresh process per round and size."""
    rng = random.Random(1)
    res = {f"{a}x{b}": [] for a, b in SWEEP}
    for _ in range(n):
        order = list(res); rng.shuffle(order)
        for s in order:
            ks = [f"extended/{s}/baseline", f"extended/{s}/int8"]; rng.shuffle(ks)
            p = subprocess.run([sys.executable, "-c", LAT_CHILD, ",".join(ks), "xnnpack"], capture_output=True, text=True, cwd=OUT)
            r = json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT")][-1][3:])
            res[s].append({k.split("/")[-1]: v for k, v in r.items()})
    out = {"cpu": R._cpu_name(), "processes": n, "raw": res}
    for s, rows in res.items():
        out[s] = {k: dict(zip(("q1", "median", "q3"), np.percentile([r[k] for r in rows], [25, 50, 75]))) for k in ("baseline", "int8")}
        out[s]["int8_over_baseline"] = dict(zip(("q1", "median", "q3"), np.percentile([r["int8"] / r["baseline"] for r in rows], [25, 50, 75])))
    dump("latency_sweep", out)


def latency(n=30):
    rng = random.Random(0)
    res = {"xnnpack": [], "noxnn": []}
    for _ in range(n):
        for mode in res:
            ks = ["baseline", "int8", "pruned"]; rng.shuffle(ks)
            p = subprocess.run([sys.executable, "-c", LAT_CHILD, ",".join(ks), mode], capture_output=True, text=True, cwd=OUT)
            res[mode].append(json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT")][-1][3:]))
    s = {"cpu": R._cpu_name(), "processes": n, "raw": res}
    for mode, rows in res.items():
        s[mode] = {k: dict(zip(("q1", "median", "q3"), np.percentile([r[k] for r in rows], [25, 50, 75]))) for k in rows[0]}
        s[mode]["int8_over_baseline"] = dict(zip(("q1", "median", "q3"), np.percentile([r["int8"] / r["baseline"] for r in rows], [25, 50, 75])))
        s[mode]["pruned_over_baseline"] = dict(zip(("q1", "median", "q3"), np.percentile([r["pruned"] / r["baseline"] for r in rows], [25, 50, 75])))
    dump("latency", s)


def merge():
    allr = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(PARTS, "*.json")))}
    with open(os.path.join(OUT, "results_extended.json"), "w") as f:
        json.dump(allr, f, indent=2)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sweep":
        sweep(int(sys.argv[2]), int(sys.argv[3]))
    else:
        {"sizes": sizes, "single": single, "latency": latency, "latency_sweep": latency_sweep, "merge": merge}[cmd]()
