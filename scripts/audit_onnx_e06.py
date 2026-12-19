"""Recalculate browser numerical evidence against the archived CPU synthetic logits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ATOL, RTOL = 2e-5, 1e-4


def metrics(reference, candidate):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 235 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid aligned logits")
    delta = np.abs(a-b)
    ra, rb = np.argsort(-a, axis=1, kind="stable")[:, :5], np.argsort(-b, axis=1, kind="stable")[:, :5]
    return {"samples": len(a), "max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
            "rmse": math.sqrt(float(np.square(delta).mean())), "allclose": bool(np.all(delta <= ATOL + RTOL * np.abs(a))),
            "top1_agreement_count": int((ra[:, 0] == rb[:, 0]).sum()),
            "top5_set_agreement_count": int(np.all(np.sort(ra,axis=1)==np.sort(rb,axis=1),axis=1).sum())}


def same(actual, reported):
    for k, v in actual.items():
        if isinstance(v, float):
            if not math.isclose(v, reported[k], abs_tol=1e-10, rel_tol=1e-9):
                raise ValueError(f"Metric mismatch {k}: {v} vs {reported[k]}")
        elif v != reported[k]: raise ValueError(f"Metric mismatch: {k}")


def aggregate(rows):
    if not rows:
        return {"cases":0,"samples":0}
    n=sum(x["samples"] for x in rows)
    return {"cases":len(rows),"samples":n,"allclose_cases":sum(x["allclose"] for x in rows),"max_abs":max(x["max_abs"] for x in rows),
            "mean_abs":sum(x["mean_abs"]*x["samples"] for x in rows)/n,
            "rmse":math.sqrt(sum(x["rmse"]**2*x["samples"] for x in rows)/n),
            "top1_agreement_count":sum(x["top1_agreement_count"] for x in rows),"top5_set_agreement_count":sum(x["top5_set_agreement_count"] for x in rows)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return {"size_bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def audit_report(report, fixture, requests):
    cases = {c["id"]: c for c in fixture["cases"]}
    ua=report["environment"]["userAgent"]
    identifying_browser="Edge" if "Edg/" in ua else "Firefox" if "Firefox/" in ua else "Chrome-like" if "Chrome/" in ua else "unidentified"
    result = {"environment":report["environment"],"user_agent_identity":identifying_browser,"preprocessing":{"passed":sum(t["passed"] for t in report["preprocessing"]),"total":len(report["preprocessing"])},
              "contract":{"passed":sum(t["passed"] for t in report["contract"]),"total":len(report["contract"])},"models":{},"errors":report["errors"],"demo":report.get("demo"),
              "resource_urls":report["resourceUrls"],"request_methods":dict(Counter(r["method"] for r in requests)),"request_paths":[r["path"] for r in requests]}
    if (report["environment"]["version"] != "1.23.2" or report["environment"]["numThreads"] != 1 or report["environment"]["provider"] != "wasm" or not report["environment"]["simd"]): raise ValueError("Unexpected actual runtime")
    for model, detail in report["models"].items():
        if model not in ("FP32","B"):raise ValueError("Unexpected model")
        rows=[];struct=[]
        for case, row in detail["cases"].items():
            m=metrics(cases[case]["cpu"][model],row["logits"]);same(m,row["metrics"]);rows.append(m)
        for rel in detail["structural"]:
            reference=detail["cases"][rel["reference"]]["logits"];candidate=detail["cases"][rel["candidate"]]["logits"]
            m=metrics([reference[i] for i in rel["reference_indices"]],[candidate[i] for i in rel["candidate_indices"]]);same(m,rel["metrics"]);struct.append({**{k:v for k,v in rel.items() if k!="metrics"},"metrics":m})
        for t in detail["timing"].values():
            raw=t["raw_ms"];assert len(raw)==5 and min(raw)>0
            same({"median_ms":float(np.median(raw)),"p95_ms":max(raw),"throughput_examples_s":1000*t["shape"][0]*len(raw)/sum(raw)},t)
        result["models"][model]={"cpu_wasm":aggregate(rows),"structural":struct,"structural_allclose":sum(s["metrics"]["allclose"] for s in struct),"repeat_checks_reported_by_browser":detail["repeats"],"loading":detail.get("loading"),"runtime_already_initialized":detail.get("runtimeAlreadyInitialized"),"first_inference_ms":next(iter(detail["cases"].values()))["firstPassMs"] if rows else None,"timing":detail["timing"],"errors":detail["errors"]}
    cross=[]
    for name,row in report["browser_B_vs_browser_FP32"].items():
        m=metrics(report["models"]["FP32"]["cases"][name]["logits"],report["models"]["B"]["cases"][name]["logits"]);same(m,row);cross.append(m)
    result["browser_B_vs_browser_FP32"]=aggregate(cross)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--bundle",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--compact",type=Path,required=True);a=p.parse_args()
    bundle=a.bundle.resolve();out=a.archive.resolve();compact=a.compact.resolve()
    if out.exists() or compact.exists() or ROOT in out.parents or ROOT not in compact.parents:raise ValueError("Require fresh external archive and repository aggregate directory")
    fixture=read(bundle/"synthetic-fixtures.json");config=read(bundle/"config.json")
    assert digest(bundle/"synthetic-fixtures.json")==config["synthetic_fixtures"] and digest(bundle/"operator_inventory.json")==config["operator_inventory"]
    for folder,key in [("assets","assets"),("runtime","runtime_assets")]:
        for name,expected in config[key].items():assert digest(bundle/folder/name)==expected
    result={"scope":"synthetic only","freeze_sha256":config["freeze_sha256"],"browser_attempts":{},"reports":{},"operator_inventory":{},"official_test_accessed":False,"real_data_evaluation":False}
    files=[p for p in bundle.iterdir() if p.is_file()]+list((bundle/"assets").iterdir())+list((bundle/"runtime").iterdir())
    for folder in sorted(bundle.glob("browser-evidence*")):
        if not (folder/"run_summary.json").exists():continue
        result["browser_attempts"][folder.name]=read(folder/"run_summary.json")
        for path in folder.iterdir():
            if not path.is_file():continue
            files.append(path)
            if path.name in ("Chrome.json","Edge.json","Firefox.json","InApp.json"):
                verified=audit_report(read(path),fixture,read(folder/(path.stem+"-requests.json")))
                verified["requested_browser"]=path.stem
                verified["identity_matches_requested"]=verified["user_agent_identity"]==("Chrome-like" if path.stem=="Chrome" else path.stem)
                result["reports"][folder.name+"/"+path.stem]=verified
    for model,g in read(bundle/"operator_inventory.json").items():
        result["operator_inventory"][model]={"opset":g["opset"],"nodes":len(g["nodes"]),"operators":dict(Counter(n["operator"] for n in g["nodes"])),"unknown_tensor_types":sum(v["type"] is None for n in g["nodes"] for v in n["inputs"]+n["outputs"]),"checker_passed":g["checker_passed"]}
    compact.mkdir(parents=True);summary=compact/"synthetic_summary.json";summary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    code=[ROOT/name for name in ("scripts/prepare_onnx_e06.py","scripts/run_onnx_e06.mjs","scripts/audit_onnx_e06.py","tests/test_onnx_e06_preprocessing.mjs","tests/test_onnx_e06_audit.py")]
    inventory={"files":[{"path":p.relative_to(bundle).as_posix(),**digest(p)} for p in sorted(files)],"aggregate_summary":digest(summary),"source_code":[{"path":"source/"+p.relative_to(ROOT).as_posix(),**digest(p)} for p in code]}
    with ZipFile(out,"x",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,p.relative_to(bundle).as_posix())
        for p in code:z.write(p,"source/"+p.relative_to(ROOT).as_posix())
        z.write(summary,"synthetic_summary.json");z.writestr("integrity_manifest.json",json.dumps(inventory,indent=2)+"\n")
    with ZipFile(out) as z:
        if z.testzip() is not None:raise ValueError("Audit archive CRC mismatch")
        for row in inventory["files"]+inventory["source_code"]:
            data=z.read(row["path"]);assert len(data)==row["size_bytes"] and hashlib.sha256(data).hexdigest()==row["sha256"]
    arc=digest(out);out.with_suffix(".zip.sha256").write_text(f"{arc['sha256']}  {out.name}\n",encoding="ascii")
    (compact/"integrity_manifest.json").write_text(json.dumps({"source_archive":{"filename":out.name,**arc},"artifacts":[{"path":summary.name,**digest(summary)}]},indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Independent metrics verified for",list(result["reports"]),"; archive",out,arc)


if __name__=="__main__":main()
