"""Prepare and execute validation-only E06 CPU evidence; audit saved outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import onnxruntime as ort
from language_identification.data.manifests import (
    ManifestKind, load_manifest, select_development_subsets,
)
from language_identification.data.wili import load_wili_partition
from language_identification.evaluation.held_out import load_freeze, sha256_file, verify_file
from language_identification.evaluation.onnx_e05 import (
    CLASSES, checked_logits, encode_batch, onnx_predict,
)
from language_identification.evaluation.metrics import compute_classification_metrics
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash
from language_identification.preprocessing.vocabulary import CharacterVocabulary

N = 23276
CHUNK = 256
MODELS = ("FP32", "B")
RUNTIMES = ("CPU", "Chrome", "Edge")
SIZES = (1, 32)
SYNTHETIC_SHA = "bd3752722ee0e494992e6972a977fa7d9087e5fe368475e56fe60843ef430a92"
FREEZE_SHA = "b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e"
PROTOCOL = ROOT / "docs/onnx_e06_validation_protocol.md"


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def put_json(path, obj):
    with path.open("xb") as f:
        f.write(json_bytes(obj))


def read_json(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def check_bytes(data, expected):
    if len(data) != expected["size_bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError("Fingerprint mismatch")
    return data


def external(path):
    path = path.resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("Private validation data must remain outside the repository")
    return path


def extract_training(archive, directory, source):
    """Open ONLY the original two development members, after opaque ZIP hashing."""
    if sha256_file(archive) != source["verified_training_archive_sha256"]:
        raise ValueError("WiLI archive SHA-256 mismatch")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != source["archive_md5"]:
            raise ValueError("WiLI archive MD5 mismatch")
    with zipfile.ZipFile(archive) as z:
        for name in ("x_train.txt", "y_train.txt"):
            matches = [i for i in z.infolist() if not i.is_dir() and Path(i.filename).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} member")
            with z.open(matches[0]) as src, (directory / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if sha256_file(directory / name) != source["source_file_sha256"][name]:
                raise ValueError(f"Training source SHA-256 mismatch: {name}")


def verified_assets(archive, bundle):
    if sha256_file(archive) != SYNTHETIC_SHA:
        raise ValueError("Synthetic audit checksum mismatch")
    if sha256_file(ROOT / "results/onnx_e05/selection/freeze_manifest.json") != FREEZE_SHA:
        raise ValueError("E05 selection freeze changed")
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("integrity_manifest.json"))
        entries = manifest["files"] + manifest["source_code"]
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError("Duplicate archive members")
        for row in entries:
            check_bytes(z.read(row["path"]), row)
        check_bytes(z.read("synthetic_summary.json"), manifest["aggregate_summary"])
        config = json.loads(z.read("config.json"))
        if config["freeze_sha256"] != FREEZE_SHA:
            raise ValueError("Unexpected synthetic freeze")
        for folder, key in (("assets", "assets"), ("runtime", "runtime_assets")):
            (bundle / folder).mkdir()
            for name, ref in config[key].items():
                data = check_bytes(z.read(folder + "/" + name), ref)
                (bundle / folder / name).write_bytes(data)
        for name in ("runtime.mjs", "preprocessing.mjs", "style.css"):
            data = z.read(name)
            if data != (ROOT / "browser_e06" / name).read_bytes():
                raise ValueError(f"Approved browser source changed: {name}")
            (bundle / name).write_bytes(data)
        lock = z.read("package-lock.json")
        if hashlib.sha256(lock).hexdigest() != config["runtime_lock_sha256"]:
            raise ValueError("Runtime lock hash mismatch")
        (bundle / "package-lock.json").write_bytes(lock)
    for name in ("validation.html", "validation.mjs"):
        shutil.copyfile(ROOT / "browser_e06" / name, bundle / name)
    return {k: config[k] for k in ("freeze_sha256", "runtime", "runtime_lock_sha256",
                                      "models", "assets", "runtime_assets")}


def prepare(archive, synthetic, bundle):
    bundle = external(bundle)
    bundle.mkdir()
    config = verified_assets(synthetic, bundle)
    freeze = load_freeze(ROOT)
    source = freeze["dataset"]
    manifest_path = ROOT / "data/splits/train_validation_manifest.csv"
    manifest = load_manifest(manifest_path, ManifestKind.FULL_TRAIN_VALIDATION)
    with tempfile.TemporaryDirectory(prefix="e06-training-source-") as work:
        extract_training(archive, Path(work), source)
        training, validation = select_development_subsets(manifest, load_wili_partition(Path(work), "train"))
        if (len(training.samples), len(validation.samples)) != (94224, N):
            raise ValueError("Unexpected fixed split size")
        del training
        encoder = LanguageLabelEncoder.load(bundle / "assets/label_encoder.json")
        vocabulary = CharacterVocabulary.load(bundle / "assets/vocabulary.json")
        rows = []
        for item in validation.samples:
            r = item.sample
            if not r.sample_id.startswith("train:") or compute_normalized_hash(r.text) != item.normalized_hash:
                raise ValueError(f"Invalid validation record {r.sample_id}")
            ids, mask = encode_batch([r.text], vocabulary)
            if not mask.all():
                raise ValueError("Unexpected singleton PAD")
            rows.append({"id": r.sample_id, "truth": encoder.get_id(r.label), "text": r.text,
                         "normalized_sha256": item.normalized_hash, "ids": ids[0].tolist()})
    if len({r["id"] for r in rows}) != N or len({r["truth"] for r in rows}) != CLASSES:
        raise ValueError("Wrong validation IDs/classes")
    (bundle / "inputs").mkdir()
    chunks = []
    for start in range(0, len(rows), CHUNK):
        name = f"chunk-{start:05d}.json"
        path = bundle / "inputs" / name
        part = rows[start:start+CHUNK]
        put_json(path, part)
        chunks.append({"name": name, "start": start, "count": len(part), **fingerprint(path)})
    benchmark = sorted(rows, key=lambda x: x["id"])[:1000]
    bench_path = bundle / "inputs/benchmark.json"
    put_json(bench_path, benchmark)
    order = [r["id"] for r in rows]
    cohort_sha = hashlib.sha256(("\n".join(r["id"] for r in benchmark)+"\n").encode()).hexdigest()
    put_json(bundle / "membership.json", [{"id": r["id"], "truth": r["truth"]} for r in rows])
    config.update({"scope": "validation", "samples": N, "classes": CLASSES, "batch_sizes": list(SIZES),
                   "chunks": chunks, "benchmark": {"name": bench_path.name, "count": 1000, **fingerprint(bench_path)},
                   "benchmark_ids_sha256": cohort_sha, "membership": fingerprint(bundle / "membership.json"),
                   "wiLi_archive": fingerprint(archive), "training_source_sha256": {k: source["source_file_sha256"][k]
                   for k in ("x_train.txt", "y_train.txt")}, "manifest": fingerprint(manifest_path),
                   "synthetic_audit": fingerprint(synthetic), "protocol": fingerprint(PROTOCOL),
                   "ordered_ids_sha256": hashlib.sha256(("\n".join(order)+"\n").encode()).hexdigest(),
                   "source": {name: fingerprint(ROOT / name) for name in ("scripts/evaluate_onnx_e06_validation.py",
                    "scripts/run_onnx_e06_validation.mjs", "browser_e06/validation.mjs", "browser_e06/validation.html",
                    "browser_e06/runtime.mjs", "browser_e06/preprocessing.mjs")},
                   "official_source_accessed": False, "training_executed": False})
    put_json(bundle / "config.json", config)
    print(f"Verified {N} validation rows, {CLASSES} classes, {len(chunks)} immutable chunks; cohort SHA {cohort_sha}", flush=True)


def read_rows(bundle, entry):
    data = check_bytes((bundle / "inputs" / entry["name"]).read_bytes(), entry)
    rows = json.loads(data)
    if len(rows) != entry["count"]:
        raise ValueError("Input row count mismatch")
    return rows


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start+size]


def padded(rows):
    width = max(len(row["ids"]) for row in rows)
    ids = np.asarray([row["ids"]+[0]*(width-len(row["ids"])) for row in rows], dtype=np.int64)
    return ids, ids != 0


def checked_config(bundle):
    c = read_json(bundle / "config.json")
    if c["scope"] != "validation" or c["samples"] != N or c["classes"] != CLASSES or c["freeze_sha256"] != FREEZE_SHA:
        raise ValueError("Invalid run configuration")
    for folder, key in (("assets", "assets"), ("runtime", "runtime_assets")):
        for name, ref in c[key].items():
            verify_file(bundle / folder / name, ref["size_bytes"], ref["sha256"])
    return c


def cpu_session(bundle, config, model):
    if ort.__version__ != "1.23.2":
        raise ValueError("Pinned CPU runtime unavailable")
    name = config["models"][model]
    t = time.perf_counter()
    data = (bundle / "assets" / name).read_bytes()
    read_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter()
    check_bytes(data, config["assets"][name])
    verify_ms = (time.perf_counter()-t)*1000
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t = time.perf_counter()
    session = ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])
    session_ms = (time.perf_counter()-t)*1000
    if session.get_providers() != ["CPUExecutionProvider"] or [i.name for i in session.get_inputs()] != ["input_ids", "attention_mask"] or [i.name for i in session.get_outputs()] != ["logits"]:
        raise ValueError("Unexpected CPU runtime contract")
    return session, {"readMs": read_ms, "verificationMs": verify_ms, "sessionMs": session_ms, "bytes": len(data)}


def write_logits(path, logits):
    arr = checked_logits(np.asarray(logits, dtype=np.float32), len(logits))
    with path.open("xb") as f:
        f.write(arr.astype("<f4", copy=False).tobytes(order="C"))


def time_passes(rows, size, call):
    grouped = list(batches(rows, size))
    times = []
    for repeat in range(7):
        elapsed = []
        for part in grouped:
            t = time.perf_counter()
            call(part)
            elapsed.append((time.perf_counter()-t)*1000)
        if repeat >= 2:
            times.append(elapsed)
    return {"warmups": 2, "passes": 5, "samples_per_pass": len(rows),
            "batch_size": size, "raw_ms": times}


def cpu_run(bundle, model):
    c = checked_config(bundle)
    out = bundle / "evidence" / "CPU" / model
    out.mkdir(parents=True)
    session, loading = cpu_session(bundle, c, model)
    bench = read_rows(bundle, c["benchmark"])
    vocabulary = CharacterVocabulary.load(bundle / "assets/vocabulary.json")
    encoder = LanguageLabelEncoder.load(bundle / "assets/label_encoder.json")
    call = lambda ids, mask: onnx_predict(session, ids, mask, len(vocabulary))
    t = time.perf_counter()
    call(*padded(bench[:1]))
    first = (time.perf_counter()-t)*1000
    elapsed = {}
    for size in SIZES:
        start = time.perf_counter()
        for entry in c["chunks"]:
            rows = read_rows(bundle, entry)
            values = np.concatenate([call(*padded(part)) for part in batches(rows, size)])
            write_logits(out / f"bs{size}-{entry['start']:05d}.f32", values)
            if entry["start"] % 2048 == 0:
                print(f"CPU {model} BS{size}: {entry['start']+len(rows)}/{N}", flush=True)
        elapsed[str(size)] = time.perf_counter()-start
    timings = {}
    for size in SIZES:
        # Build tensors outside the model-only timing boundary.
        encoded = [padded(part) for part in batches(bench, size)]
        raw = []
        for repeat in range(7):
            values = []
            for ids, mask in encoded:
                t = time.perf_counter()
                call(ids, mask)
                values.append((time.perf_counter()-t)*1000)
            if repeat >= 2:
                raw.append(values)
        timings[f"model_bs{size}"] = {"warmups": 2, "passes": 5, "samples_per_pass": len(bench),
                                         "batch_size": size, "raw_ms": raw}
    def end_to_end(part):
        ids, mask = encode_batch([r["text"] for r in part], vocabulary)
        result = call(ids, mask)
        return [[encoder.get_label(int(i)) for i in r] for r in np.argsort(-result, axis=1, kind="stable")[:, :5]]
    timings["end_to_end_bs1"] = time_passes(bench, 1, end_to_end)
    mixed, single = [], []
    for part in batches(bench, 32):
        ids, mask = padded(part)
        mixed.append(call(ids, mask))
        single.extend(call(ids[i:i+1], mask[i:i+1]) for i in range(len(part)))
    write_logits(out / "composition-mixed.f32", np.concatenate(mixed))
    write_logits(out / "composition-singleton.f32", np.concatenate(single))
    report = {"scope": "validation", "model": model, "runtime": "CPU", "samples": N,
              "environment": {"version": ort.__version__, "provider": "CPUExecutionProvider", "threads": 1,
              "interOpThreads": 1, "executionMode": "sequential", "graphOptimization": "all",
              "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
              "processor": platform.processor(), "logicalCpus": os.cpu_count(),
              "unicode": unicodedata.unidata_version}, "loading": loading, "first_inference_ms": first,
              "timings": timings, "evaluation_seconds": elapsed, "benchmark_ids_sha256": c["benchmark_ids_sha256"],
              "config_sha256": sha256_file(bundle / "config.json"), "errors": []}
    put_json(out / "report.json", report)
    print(f"Completed CPU {model}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--authorize-validation", action="store_true")
    p.add_argument("--bundle", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--wili", type=Path, required=True)
    prep.add_argument("--synthetic", type=Path, required=True)
    cpu = sub.add_parser("cpu")
    cpu.add_argument("--model", choices=MODELS, required=True)
    a = p.parse_args()
    if not a.authorize_validation:
        p.error("Explicit validation-only authorization is required")
    if a.command == "prepare":
        prepare(a.wili, a.synthetic, a.bundle)
    elif a.command == "cpu":
        cpu_run(external(a.bundle), a.model)


if __name__ == "__main__":
    main()
