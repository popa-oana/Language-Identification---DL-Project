"""Prepare private browser assets and synthetic fixtures, never read WiLI source data."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import onnx
from language_identification.evaluation.inputs import prepare_input
from language_identification.evaluation.onnx_e05 import encode_batch, validate_inputs
from language_identification.preprocessing.normalization import normalize_text
from language_identification.preprocessing.vocabulary import CharacterVocabulary
from language_identification.preprocessing.labels import LanguageLabelEncoder

FREEZE_SHA = "b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e"
RUNTIME_FILES = {
    "ort.wasm.min.mjs": (49856, "69751720f611e37d1ce2fa3c6ebaa80f949014752636c5f8887a63d40feadcc7"),
    "ort-wasm-simd-threaded.mjs": (20321, "90a557d15c02bac4504d95b67f431d8594635ed2a0a62a7f2cd83d090ff91d3e"),
    "ort-wasm-simd-threaded.wasm": (11905541, "45eaee27761ad883742a8d4b8fce1538d60ce43b51adf1726fafccc59b8c1a15"),
}
LOCK_SHA = "d7953197cce013a65507faf64b5378b63469f35bb61d683a6b7840e0e642793f"


def fingerprint(data):
    return {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verify(data, expected, name):
    if any(fingerprint(data)[k] != expected[k] for k in ("size_bytes", "sha256")):
        raise ValueError(f"Fingerprint mismatch: {name}")
    return data


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def graph_inventory(path):
    """Record actual serialized operator/type information, not kernel availability."""
    raw = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(raw, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(raw)
    types = {v.name: onnx.helper.printable_type(v.type) for v in [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]}
    initializers = {i.name: {"dtype": onnx.TensorProto.DataType.Name(i.data_type), "shape": list(i.dims)} for i in raw.graph.initializer}
    types.update({name: f"{item['dtype']}{item['shape']}" for name, item in initializers.items()})
    def attribute(a):
        # Avoid serializing numerical tensor payloads; retain type/shape/value for other attributes.
        if a.type == onnx.AttributeProto.TENSOR:
            return {"tensor_dtype": onnx.TensorProto.DataType.Name(a.t.data_type), "shape": list(a.t.dims)}
        return str(a)
    ops = {o.domain: o.version for o in raw.opset_import}
    return {"opset": ops, "checker_passed": True, "initializers": initializers,
            "input_contract": {v.name: types[v.name] for v in raw.graph.input},
            "output_contract": {v.name: types[v.name] for v in raw.graph.output},
            "nodes": [{"name": n.name, "operator": n.op_type, "domain": n.domain, "opset": ops[n.domain],
                       "inputs": [{"name": v, "type": types.get(v)} for v in n.input],
                       "outputs": [{"name": v, "type": types.get(v)} for v in n.output],
                       "attributes": {a.name: attribute(a) for a in n.attribute}} for n in raw.graph.node],
            "kernel_support": "Not established by static inventory; complete-model WASM execution is required."}


def preprocess_fixtures(vocabulary):
    inputs = {
        "accent": ["  Cafe\u0301\t déjà  "], "scripts": ["Հայերեն 日本語 العربية Ελληνικά", "中文 한국어 हिन्दी"],
        "whitespace": ["a" + "".join(chr(i) for i in range(0x10000) if chr(i).isspace()) + "b"],
        "nonwhitespace": ["a\ufeff\u200bb"], "supplementary": ["🚀𐍈𠀀"], "unknown": ["\U0010ffff"],
        "symbols": ["NaN?! 123\x00"], "length511": ["a" * 510 + "🚀"],
        "length512": ["a" * 511 + "🚀"], "length513": ["a" * 511 + "🚀b"],
        "normalize_before_truncate": ["e\u0301" * 513], "padding": ["a", "abcd", "🚀汉"],
        "truncate_space": ["a" * 511 + " b"],
    }
    valid = []
    for name, texts in inputs.items():
        ids, mask = encode_batch(texts, vocabulary)
        prepared = [prepare_input(t) for t in texts]
        valid.append({"name": name, "texts": texts, "expected": {"prepared": [{"normalized": normalize_text(t), "prefix": p.prefix, "normalizedLength": p.normalized_length} for t, p in zip(texts, prepared)], "ids": ids.tolist(), "mask": mask.tolist()}})
    invalid = [{"name": name, "texts": texts} for name, texts in [("empty", [""]), ("whitespace_only", [" \t\u001c"]), ("unpaired_surrogate", ["\ud800"]), ("nonstring", [123]), ("empty_batch", [])]]
    for fixture in invalid:
        try:
            encode_batch(fixture["texts"], vocabulary)
        except (ValueError, TypeError, UnicodeError):
            continue
        raise AssertionError(f"Python accepted invalid fixture {fixture['name']}")
    return {"valid": valid, "invalid": invalid}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--runtime-project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    if out.exists() or out == ROOT or ROOT in out.parents:
        raise ValueError("Choose a fresh external output directory")
    freeze_bytes = (ROOT / "results/onnx_e05/selection/freeze_manifest.json").read_bytes()
    if fingerprint(freeze_bytes)["sha256"] != FREEZE_SHA:
        raise ValueError("E05 freeze changed")
    freeze = json.loads(freeze_bytes)
    if freeze["selected_variant"] != "linear_embedding":
        raise ValueError("Unexpected selected candidate")
    archive = freeze["synthetic_model_archive"]
    archive_bytes = verify((a.archives / archive["name"]).read_bytes(), archive, archive["name"])
    va = freeze["validation_archive"]
    verify((a.archives / va["filename"]).read_bytes(), va, va["filename"])  # hash only; never open validation data
    lock = (a.runtime_project / "package-lock.json").read_bytes()
    if fingerprint(lock)["sha256"] != LOCK_SHA:
        raise ValueError("Runtime dependency lock changed")
    runtime = a.runtime_project / "node_modules/onnxruntime-web"
    if json.loads((runtime / "package.json").read_text(encoding="utf-8"))["version"] != "1.23.2":
        raise ValueError("Runtime version mismatch")
    runtime_bytes = {name: verify((runtime / "dist" / name).read_bytes(), {"size_bytes": size, "sha256": sha}, name) for name, (size, sha) in RUNTIME_FILES.items()}
    out.mkdir()
    assets = out / "assets"; assets.mkdir()
    (out / "runtime").mkdir()
    for name, value in runtime_bytes.items():
        (out / "runtime" / name).write_bytes(value)
    (out / "package-lock.json").write_bytes(lock)
    for source in (ROOT / "browser_e06").iterdir():
        if source.is_file():
            shutil.copyfile(source, out / source.name)
    mapping_paths = [ROOT / "results/preprocessing/full" / name for name in ("vocabulary.json", "label_encoder.json")]
    for path in mapping_paths:
        data = verify(path.read_bytes(), freeze["source_fingerprints"][path.relative_to(ROOT).as_posix()], str(path))
        (assets / path.name).write_bytes(data)
    vocabulary = CharacterVocabulary.load(mapping_paths[0]); LanguageLabelEncoder.load(mapping_paths[1])
    models = {}; inventories = {}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as z:
        src = verify(z.read("integrity_manifest.json"), archive["source_integrity_manifest"], "synthetic manifest")
        m = json.loads(src)
        for item in m["artifacts"]: verify(z.read(item["path"]), item, item["path"])
        for role, name in [("reference", "FP32"), ("selected", "B")]:
            model = freeze["models"][role]; member = model["archive_member"]
            (assets / member).write_bytes(verify(z.read(member), model, member))
            models[name] = member; inventories[name] = graph_inventory(assets / member)
        inputs = np.load(io.BytesIO(z.read("synthetic_inputs.npz")), allow_pickle=False)
        logits = np.load(io.BytesIO(z.read("synthetic_logits.npz")), allow_pickle=False)
        report = json.loads(z.read("synthetic_report.json"))
        if report["scope"] != "synthetic only" or report["official_source_accessed"] or report["validation_source_accessed"]:
            raise ValueError("Unexpected synthetic archive scope")
        cases = []
        for n in report["cases"]:
            ids, mask = inputs[n+"_ids"], inputs[n+"_mask"]; validate_inputs(ids, mask, len(vocabulary))
            references = {key: logits[prefix+"_"+n].tolist() for key, prefix in [("FP32", "fp32"), ("B", "linear_embedding")]}
            cases.append({"id": n, "ids": ids.tolist(), "mask": mask.tolist(), "cpu": references})
        if len(cases) != 20 or sum(len(c["ids"]) for c in cases) != 87:
            raise ValueError("Unexpected E05 case count")
    fixtures = {"preprocessing": preprocess_fixtures(vocabulary), "cases": cases,
                "structural": [{k: row[k] for k in ("reference", "candidate", "reference_indices", "candidate_indices")} for row in report["structural_comparisons"]["fp32"]],
                "repeat_cases": list(report["bitwise_repeats"]["fp32"])}
    write_json(out / "synthetic-fixtures.json", fixtures)
    write_json(out / "operator_inventory.json", inventories)
    config = {"scope": "synthetic only", "freeze_sha256": FREEZE_SHA, "synthetic_archive_sha256": archive["sha256"],
              "validation_archive_sha256_verified_only": va["sha256"], "runtime": "1.23.2", "runtime_lock_sha256": LOCK_SHA,
              "models": models, "assets": {p.name: fingerprint(p.read_bytes()) for p in sorted(assets.iterdir())},
              "runtime_assets": {name: fingerprint(b) for name, b in runtime_bytes.items()},
              "synthetic_fixtures": fingerprint((out / "synthetic-fixtures.json").read_bytes()), "operator_inventory": fingerprint((out / "operator_inventory.json").read_bytes())}
    write_json(out / "config.json", config)
    print(f"Verified frozen archives, models, mappings and runtime; prepared {len(cases)} cases, {len(fixtures['preprocessing']['valid'])} preprocessing fixtures in {out}")


if __name__ == "__main__":
    main()
