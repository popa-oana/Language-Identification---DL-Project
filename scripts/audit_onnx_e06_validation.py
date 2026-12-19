"""Recalculate E06 metrics and export only complete, aligned validation evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np
from evaluate_onnx_e06_validation import (
    ROOT, N, CLASSES, MODELS, RUNTIMES, SIZES, PROTOCOL, checked_config,
    external, fingerprint, put_json, read_json, read_rows, sha256_file,
)
from language_identification.data.manifests import (
    DevelopmentPartition, ManifestKind, load_manifest,
)
from language_identification.evaluation.metrics import compute_classification_metrics
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash
from language_identification.preprocessing.vocabulary import CharacterVocabulary
from language_identification.evaluation.onnx_e05 import encode_batch


ATOL, RTOL = 2e-5, 1e-4
GLOBAL = ("accuracy","macro_f1","macro_precision","macro_recall","total_support")


def load_logits(path, count):
    if path.stat().st_size != count * CLASSES * 4:
        raise ValueError(f"Incorrect logit byte length: {path}")
    a = np.fromfile(path, dtype="<f4").reshape(count, CLASSES)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite logits: {path}")
    return a


def top_indices(a):
    return np.argsort(-a, axis=1, kind="stable")[:, :5]


def compare_logits(reference, candidate, truth=None):
    """Same-graph or cross-graph numeric drift, stable agreement, paired errors."""
    if reference.shape != candidate.shape or reference.ndim != 2 or not len(reference) or reference.shape[1] != CLASSES:
        raise ValueError("Invalid aligned logit shape")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Nonfinite logits")
    a, b = reference.astype(np.float64), candidate.astype(np.float64)
    delta = np.abs(a-b)
    close = delta <= ATOL + RTOL*np.abs(a)
    ra, rb = top_indices(reference), top_indices(candidate)
    eq1 = ra[:,0] == rb[:,0]
    eq5 = np.all(np.sort(ra,axis=1)==np.sort(rb,axis=1),axis=1)
    result = {"samples": len(a),"max_abs": float(delta.max()),"mean_abs": float(delta.mean()),
              "rmse": float(np.sqrt(np.square(delta).mean())), "allclose": bool(close.all()),
              "allclose_rows": int(close.all(axis=1).sum()), "allclose_elements": int(close.sum()),
              "top1_agreement_count": int(eq1.sum()), "top5_set_agreement_count": int(eq5.sum()),
              "top1_agreement": float(eq1.mean()),"top5_set_agreement": float(eq5.mean())}
    if truth is not None:
        if truth.shape != (len(a),):
            raise ValueError("Truth must align with logits")
        x, y = ra[:,0] == truth, rb[:,0] == truth
        result.update({"both_correct": int((x&y).sum()),"reference_only_correct": int((x&~y).sum()),
                       "candidate_only_correct": int((~x&y).sum()),"both_wrong": int((~x&~y).sum())})
    return result


def timing_summary(t):
    size = t["batch_size"]
    if size not in SIZES or t["warmups"] != 2 or t["passes"] != 5 or t["samples_per_pass"] != 1000:
        raise ValueError("Timing protocol mismatch")
    raw = np.asarray(t["raw_ms"], dtype=np.float64)
    if raw.shape != (5,math.ceil(1000/size)) or not np.isfinite(raw).all() or np.any(raw<=0):
        raise ValueError("Missing or invalid timing samples")
    flat = np.sort(raw.ravel())
    return {"batch_size":size,"observations":len(flat),"median_ms":float(np.median(flat)),
            "p95_ms":float(flat[math.ceil(.95*len(flat))-1]),"throughput_examples_s":float(5000000/raw.sum()),
            "total_timed_ms":float(raw.sum())}


def verify_membership(bundle, config):
    membership = bundle / "membership.json"
    if fingerprint(membership) != config["membership"]:
        raise ValueError("Membership bytes mismatch")
    entries = read_json(membership)
    manifest_path=ROOT/"data/splits/train_validation_manifest.csv"
    if fingerprint(manifest_path)!=config["manifest"] or fingerprint(PROTOCOL)!=config["protocol"]:
        raise ValueError("Frozen manifest or execution protocol changed")
    records = load_manifest(manifest_path,ManifestKind.FULL_TRAIN_VALIDATION)
    labels = LanguageLabelEncoder.load(bundle/"assets/label_encoder.json")
    vocabulary=CharacterVocabulary.load(bundle/"assets/vocabulary.json")
    expected_hashes={r.sample_id:r.normalized_hash for r in records.records
                     if r.partition==DevelopmentPartition.VALIDATION}
    expected = [{"id":r.sample_id,"truth":labels.get_id(r.label)}
                for r in records.records if r.partition == DevelopmentPartition.VALIDATION]
    if entries != expected or len(entries)!=N:
        raise ValueError("Validation membership/order mismatch")
    ordered = []
    for entry in config["chunks"]:
        if entry["start"] != len(ordered):
            raise ValueError("Incorrect chunk order")
        rows = read_rows(bundle,entry)
        for r in rows:
            if (r["normalized_sha256"]!=expected_hashes.get(r["id"])
                    or compute_normalized_hash(r["text"])!=r["normalized_sha256"]
                    or encode_batch([r["text"]],vocabulary)[0][0].tolist()!=r["ids"]):
                raise ValueError("Validation text or token mismatch")
        ordered.extend({"id":r["id"],"truth":r["truth"]} for r in rows)
    if ordered != entries:
        raise ValueError("Chunk membership mismatch")
    benchmark = read_rows(bundle,config["benchmark"])
    if [{"id":r["id"],"truth":r["truth"]} for r in benchmark] != sorted(entries,key=lambda r:r["id"])[:1000]:
        raise ValueError("Benchmark membership mismatch")
    return np.asarray([r["truth"] for r in entries]), labels


def assess(bundle, config):
    truth, encoder = verify_membership(bundle,config)
    scores, timing, logs, paired, composition = {},{}, {},{},{}
    all_logits = {}
    source_sha = sha256_file(bundle/"config.json")
    for runtime in RUNTIMES:
        for model in MODELS:
            path = bundle/"evidence"/runtime/model
            r = read_json(path/"report.json")
            if (r["runtime"],r["model"],r["scope"],r["samples"],r["config_sha256"]) != (runtime,model,"validation",N,source_sha) or r["errors"]:
                raise ValueError("Incomplete or invalid run report")
            if r["benchmark_ids_sha256"] != config["benchmark_ids_sha256"]:
                raise ValueError("Timing cohort mismatch")
            env = r["environment"]
            if runtime=="CPU":
                if env["provider"]!="CPUExecutionProvider" or env["threads"]!=1 or env["interOpThreads"]!=1:
                    raise ValueError("Unexpected CPU runtime")
            else:
                if env["provider"]!="wasm" or env["numThreads"]!=1 or not env["simd"] or not env["crossOriginIsolated"]:
                    raise ValueError("Unexpected WASM runtime")
                ua=env["userAgent"]
                if (runtime=="Edge" and "Edg/" not in ua) or (runtime=="Chrome" and ("Chrome/" not in ua or "Edg/" in ua)):
                    raise ValueError("Wrong browser")
                if not r["preprocessing"]["normalized_hashes_and_token_ids_checked"]:
                    raise ValueError("Preprocessing was not checked")
            if env["version"]!="1.23.2":
                raise ValueError("Unexpected ORT version")
            key=runtime+"/"+model
            logs[key]={k:v for k,v in r.items() if k!="timings"}
            timing[key]={k:timing_summary(v) for k,v in r["timings"].items()}
            if set(timing[key])!={"model_bs1","model_bs32","end_to_end_bs1"}:
                raise ValueError("Missing timing condition")
            for size in SIZES:
                parts=[load_logits(path/f"bs{size}-{entry['start']:05d}.f32",entry["count"]) for entry in config["chunks"]]
                logits=np.concatenate(parts)
                if logits.shape!=(N,CLASSES):raise ValueError("Incomplete evaluation")
                all_logits[runtime,model,size]=logits
                pred=top_indices(logits)[:,0]
                metrics=compute_classification_metrics(truth,pred,CLASSES).to_dict()
                del metrics["confusion_matrix"]
                scores[f"{key}/BS{size}"]=metrics
            composition[key]=compare_logits(load_logits(path/"composition-singleton.f32",1000),
                                             load_logits(path/"composition-mixed.f32",1000))
    for model in MODELS:
        for size in SIZES:
            for runtime in ("Chrome","Edge"):
                paired[f"CPU/{model}/BS{size} -> {runtime}/{model}/BS{size}"]=compare_logits(
                    all_logits["CPU",model,size],all_logits[runtime,model,size],truth)
            paired[f"Chrome/{model}/BS{size} -> Edge/{model}/BS{size}"]=compare_logits(
                all_logits["Chrome",model,size],all_logits["Edge",model,size],truth)
    for runtime in RUNTIMES:
        for size in SIZES:
            paired[f"{runtime}/FP32/BS{size} -> {runtime}/B/BS{size}"]=compare_logits(
                all_logits[runtime,"FP32",size],all_logits[runtime,"B",size],truth)
        for model in MODELS:
            paired[f"{runtime}/{model}/BS1 -> {runtime}/{model}/BS32"]=compare_logits(
                all_logits[runtime,model,1],all_logits[runtime,model,32],truth)
    for key, result in paired.items():
        a,b=key.split(" -> ")
        for metric in GLOBAL[:-1]:
            result[f"{metric}_delta_pp"]=100*(scores[b][metric]-scores[a][metric])
    return scores,paired,composition,timing,logs,encoder


def output_tables(out,scores,paired,composition,timing,logs,encoder):
    out.mkdir(parents=True)
    put_json(out/"validation_summary.json",{"scope":"validation","samples":N,"classes":CLASSES,
        "metrics":scores,"paired":paired,"fixed_width_composition":composition,
        "timing":timing,"run_reports":logs,"official_source_accessed":False})
    with (out/"global_metrics.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["runtime","model","batch_size",*GLOBAL])
        writer.writeheader()
        for key,m in scores.items():
            rt,model,size=key.split("/")
            writer.writerow({"runtime":rt,"model":model,"batch_size":int(size[2:]),**{k:m[k] for k in GLOBAL}})
    with (out/"per_language_metrics.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["runtime","model","batch_size","language","class_id","support",
            "true_positives","false_positives","false_negatives","precision","recall","f1"])
        writer.writeheader()
        for key,m in scores.items():
            rt,model,size=key.split("/")
            for row in m["per_class"]:
                writer.writerow({"runtime":rt,"model":model,"batch_size":int(size[2:]),
                                 "language":encoder.get_label(row["class_id"]),**row})
    for name,rows in (("paired_comparisons.csv",paired),("fixed_width_composition.csv",composition)):
        with (out/name).open("x",encoding="utf-8",newline="") as stream:
            fields=list(next(iter(rows.values())))
            writer=csv.DictWriter(stream,fieldnames=["comparison",*fields]);writer.writeheader()
            for key, row in rows.items():writer.writerow({"comparison":key,**row})


def archive_run(bundle,out,archive):
    """Archive private logits and timings, but not raw texts or encoded inputs."""
    archive=external(archive)
    if archive.exists():raise FileExistsError(archive)
    files=[(bundle/"config.json","config.json"),(bundle/"membership.json","membership.json"),
           (PROTOCOL,"source/docs/"+PROTOCOL.name)]
    for path in sorted((bundle/"evidence").rglob("*")):
        if path.is_file():files.append((path,path.relative_to(bundle).as_posix()))
    for path in sorted(out.iterdir()):
        if path.is_file():files.append((path,"aggregate/"+path.name))
    config=read_json(bundle/"config.json")
    for name,ref in config["source"].items():
        path=ROOT/name
        if fingerprint(path)!=ref:raise ValueError(f"Execution source changed: {name}")
        files.append((path,"source/"+name))
    files.append((Path(__file__),"source/scripts/"+Path(__file__).name))
    test=ROOT/"tests/test_onnx_e06_validation_audit.py"
    files.append((test,"source/tests/"+test.name))
    manifest={"scope":"validation","files":[{"path":name,**fingerprint(path)} for path,name in files]}
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path,name in files:z.write(path,name)
        z.writestr("integrity_manifest.json",json.dumps(manifest,indent=2)+"\n")
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError("CRC mismatch")
        for entry in manifest["files"]:
            with z.open(entry["path"]) as f:
                if z.getinfo(entry["path"]).file_size!=entry["size_bytes"] or hashlib.file_digest(f,"sha256").hexdigest()!=entry["sha256"]:
                    raise ValueError("Archive member integrity failure")
    ref=fingerprint(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{ref['sha256']}  {archive.name}\n",encoding="ascii")
    put_json(out/"integrity_manifest.json",{"source_archive":{"filename":archive.name,**ref},
        "artifacts":[{"path":p.name,**fingerprint(p)} for p in sorted(out.iterdir())]})
    print(archive,ref)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--compact",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    args=p.parse_args()
    b=external(args.bundle)
    out=args.compact.resolve()
    if ROOT not in out.parents or out.exists():raise ValueError("Choose fresh compact output beneath repository")
    config=checked_config(b)
    output_tables(out,*assess(b,config))
    archive_run(b,out,args.archive)


if __name__=="__main__":main()
