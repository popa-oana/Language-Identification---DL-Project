"""Authorized frozen ONNX held-out evaluation: prepare, then audit saved BS1 predictions."""
import argparse
import csv
import hashlib
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from language_identification.evaluation.held_out import load_freeze, official_records, sha256_file, verify_file
from language_identification.evaluation.inputs import prepare_input
from language_identification.evaluation.metrics import compute_classification_metrics
from language_identification.evaluation.comparison import PairedPrediction
from language_identification.evaluation.bootstrap import paired_bootstrap
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.vocabulary import CharacterVocabulary

FREEZE = ROOT / "results/onnx_e05/selection/freeze_manifest.json"
FREEZE_SHA = "b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e"
E06_SHA = "bd3752722ee0e494992e6972a977fa7d9087e5fe368475e56fe60843ef430a92"
PROTOCOL = ROOT / "docs/onnx_held_out_protocol.md"
LABELS = ROOT / "results/preprocessing/full/label_encoder.json"
VOCAB = ROOT / "results/preprocessing/full/vocabulary.json"
METRICS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(path):
    return dict(size_bytes=path.stat().st_size, sha256=sha256_file(path))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(path, rows):
    require(bool(rows), "Empty export")
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_bundle(bundle, archive):
    require(sha256_file(FREEZE) == FREEZE_SHA, "E05 freeze mismatch")
    selection = json.loads(FREEZE.read_bytes())
    require(selection["decision_status"] == "owner_approved" and selection["selected_variant"] == "linear_embedding",
            "Wrong candidate selection")
    require(sha256_file(archive) == E06_SHA, "Archived runtime mismatch")
    require(archive.with_name(archive.name+".sha256").read_text().split()[0] == E06_SHA, "E06 sidecar mismatch")
    config = json.loads((bundle/"config.json").read_bytes())
    with ZipFile(archive) as z:
        require((bundle/"config.json").read_bytes() == z.read("config.json"), "Bundle config mismatch")
        require((bundle/"chrome_reference.json").read_bytes() == z.read("browser-evidence-chrome-manual/Chrome.json"),
                "Archived synthetic reference mismatch")
        for group, directory in (("assets", "assets"), ("runtime_assets", "runtime")):
            for n, ref in config[group].items():
                verify_file(bundle/directory/n, ref["size_bytes"], ref["sha256"])
    for model, choice in (("FP32", "reference"), ("B", "selected")):
        ref = selection["models"][choice]
        require(config["models"][model] == ref["archive_member"], "Graph filename mismatch")
        verify_file(bundle/"assets"/ref["archive_member"], ref["size_bytes"], ref["sha256"])
    for p in (LABELS, VOCAB):
        require(p.read_bytes() == (bundle/"assets"/p.name).read_bytes(), "Frozen mapping mismatch")
    preflight = json.loads((bundle/"preflight.json").read_bytes())
    require(preflight["passed"] and len(preflight["checks"]) == 10 and
            all(r["top1_chrome"] for r in preflight["checks"]), "Synthetic preflight failed")
    return selection, config, preflight


def prepare(wili, bundle, e06, out):
    """Open authorized official source only after verification and known-sample preflight."""
    selection, config, preflight = verify_bundle(bundle, e06)
    freeze = load_freeze(ROOT)
    data = freeze["dataset"]
    require(sha256_file(wili) == data["verified_training_archive_sha256"], "WiLI archive SHA mismatch")
    with wili.open("rb") as f:
        md5 = hashlib.file_digest(f, "md5").hexdigest()
    require(md5 == "3dc5bd41587811ad6b0d04ae2f235f84", "WiLI MD5 mismatch")
    require(not out.exists() and not out.resolve().is_relative_to(ROOT), "Use fresh external output")
    encoder, vocab = LanguageLabelEncoder.load(LABELS), CharacterVocabulary.load(VOCAB)
    with tempfile.TemporaryDirectory(prefix="onnx-official-source-") as tmp:
        target = Path(tmp)
        with ZipFile(wili) as z:
            for name in ("x_test.txt", "y_test.txt"):
                members = [x for x in z.namelist() if Path(x).name == name]
                require(len(members) == 1, "Missing or duplicate official source member")
                with z.open(members[0]) as src, (target/name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                require(sha256_file(target/name) == data["source_file_sha256"][name], "Official source mismatch")
        rows = official_records(target, ROOT, encoder, authorized=True)
    require(len(rows) == 117500 and sum(not r.overlaps_official_training for r in rows) == 114353
            and len({r.true_label_id for r in rows}) == 235, "Official scope mismatch")
    out.mkdir()
    metadata = []
    with (out/"encoded_inputs.bin").open("xb") as f:
        f.write(struct.pack("<I", len(rows)))
        for r in rows:
            prepared = prepare_input(r.text)
            ids = [vocab.get_id(c) for c in prepared.prefix]
            require(0 < len(ids) <= 512 and all(0 < i < 10363 for i in ids), "Invalid prepared input")
            f.write(struct.pack("<H",len(ids)))
            f.write(struct.pack(f"<{len(ids)}H", *ids))
            metadata.append(dict(sample_id=r.sample_id, true_label_id=r.true_label_id,
                                 overlaps_official_training=r.overlaps_official_training,
                                 normalized_length=prepared.normalized_length, effective_length=len(ids)))
    write_csv(out/"private_membership.csv", metadata)
    write_json(out/"preparation.json", dict(
        official_samples=len(rows), non_overlap_samples=114353, classes=235,
        wili_sha256=data["verified_training_archive_sha256"], wili_md5=md5,
        official_members={n:data["source_file_sha256"][n] for n in ("x_test.txt","y_test.txt")},
        split_manifest=data["split_manifest_fingerprints"]["data/splits/test_overlap_manifest.csv"],
        e05_freeze=fingerprint(FREEZE), e06_archive=fingerprint(e06), protocol=fingerprint(PROTOCOL),
        models={k:selection["models"][v]["sha256"] for k,v in (("FP32","reference"),("B","selected"))},
        runtime_assets=config["runtime_assets"], preflight=preflight,
        sources={p.relative_to(ROOT).as_posix():fingerprint(p) for p in
                 (Path(__file__).resolve(), ROOT/"scripts/run_onnx_held_out.mjs", LABELS, VOCAB,
                  ROOT/"src/language_identification/evaluation/held_out.py",
                  ROOT/"src/language_identification/evaluation/inputs.py")},
        encoded_inputs=fingerprint(out/"encoded_inputs.bin"), membership=fingerprint(out/"private_membership.csv")))
    print("Verified and encoded 117,500 official records; 114,353 non-overlap.", flush=True)


def summarize(truth, top, labels):
    """Independent array counters provide agreement and paired changes with fixed-label scores."""
    require(top.shape == (len(truth), 2, 5) and len(truth)>0 and
            np.all((top>=0)&(top<235)), "Prediction shape/range")
    require(np.all(np.diff(np.sort(top,axis=2),axis=2)>0), "Duplicate Top-5 label")
    a,b=top[:,0,0],top[:,1,0]
    scores=[compute_classification_metrics(truth,p,235) for p in (a,b)]
    correct_a,correct_b=a==truth,b==truth
    both=int(np.sum(correct_a&correct_b)); only_a=int(np.sum(correct_a&~correct_b))
    only_b=int(np.sum(~correct_a&correct_b)); neither=int(np.sum(~correct_a&~correct_b))
    paired=dict(samples=len(truth), top1_agreement_count=int(np.sum(a==b)),
                top5_set_agreement_count=int(np.sum(np.all(np.sort(top[:,0],axis=1)==np.sort(top[:,1],axis=1),axis=1))),
                both_correct=both, fp32_only_correct=only_a, int8_b_only_correct=only_b, both_wrong=neither,
                **{f"{k}_delta_pp":100*(getattr(scores[1],k)-getattr(scores[0],k)) for k in METRICS})
    require(sum((both,only_a,only_b,neither))==len(truth), "Transition mismatch")
    require(abs(paired["accuracy_delta_pp"]-100*(only_b-only_a)/len(truth))<1e-10,"Accuracy delta mismatch")
    global_rows=[]; languages=[]; differences=[]
    for name,p,m in zip(("FP32","INT8 B"),(a,b),scores,strict=True):
        # Independent bincount calculation checks the library metrics for every label.
        support=np.bincount(truth,minlength=235); predicted=np.bincount(p,minlength=235)
        tp=np.bincount(truth[truth==p],minlength=235)
        ratio=lambda x,y:np.divide(x,y,out=np.zeros(235,dtype=float),where=y!=0)
        f1=ratio(2*tp,support+predicted); precision=ratio(tp,predicted); recall=ratio(tp,support)
        require(np.allclose([m.accuracy,m.macro_f1,m.macro_precision,m.macro_recall],
                            [tp.sum()/len(truth),f1.mean(),precision.mean(),recall.mean()],rtol=0,atol=1e-12),"Metric mismatch")
        global_rows.append(dict(model=name,samples=len(truth),**{k:getattr(m,k) for k in METRICS}))
        for c,r in enumerate(m.per_class):
            require(np.allclose([r.precision,r.recall,r.f1],[precision[c],recall[c],f1[c]],rtol=0,atol=1e-12),
                    "Language metric mismatch")
            languages.append(dict(model=name,class_id=c,language=labels[c],support=r.support,
                                  true_positives=r.true_positives,false_positives=r.false_positives,
                                  false_negatives=r.false_negatives,precision=r.precision,recall=r.recall,f1=r.f1))
    for c,(r,s) in enumerate(zip(scores[0].per_class,scores[1].per_class,strict=True)):
        differences.append(dict(class_id=c,language=labels[c],support=r.support,
                                prediction_disagreements=int(np.sum((truth==c)&(a!=b))),
                                **{f"{k}_delta_pp":100*(getattr(s,k)-getattr(r,k)) for k in ("precision","recall","f1")}))
    return global_rows,languages,differences,paired


def audit(work, predictions, result, public):
    """Audit the private predictions and derive both scopes; no additional inference."""
    require(not public.exists() and not public.resolve().is_relative_to(ROOT),"Fresh external aggregate directory required")
    prep=json.loads((work/"preparation.json").read_bytes())
    runtime=json.loads(predictions.with_name(predictions.name+".json").read_bytes())
    require(runtime["samples"]==117500 and runtime["runtime"]==prep["preflight"]["runtime"]
            and runtime["input_sha256"]==prep["encoded_inputs"]["sha256"] and
            runtime["output_sha256"]==sha256_file(predictions),"Run provenance mismatch")
    require(fingerprint(work/"private_membership.csv")==prep["membership"],"Membership changed")
    with (work/"private_membership.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==117500 and all(r["sample_id"]==f"test:{i+1:06d}" for i,r in enumerate(rows)),"Official ID mismatch")
    require(all(r["overlaps_official_training"] in ("True","False") for r in rows),"Invalid overlap flag")
    truth=np.array([int(r["true_label_id"]) for r in rows]); overlap=np.array([r["overlaps_official_training"]=="True" for r in rows])
    require(np.all((truth>=0)&(truth<235)) and np.sum(~overlap)==114353,"Class/scope mismatch")
    top=np.fromfile(predictions,dtype="<u2").reshape(len(rows),2,5)
    labels=LanguageLabelEncoder.load(LABELS).id_to_label
    public.mkdir()
    metrics=[]; languages=[]; diffs=[]; paired=[]; intervals=[]; boot_rows=[]
    for scope,flag in (("official",np.ones(len(rows),dtype=bool)),("non_overlap",~overlap)):
        a,b,c,d=summarize(truth[flag],top[flag],labels)
        metrics.extend(dict(scope=scope,**r) for r in a); languages.extend(dict(scope=scope,**r) for r in b)
        diffs.extend(dict(scope=scope,**r) for r in c); paired.append(dict(scope=scope,**d))
        pairs=[PairedPrediction(rows[i]["sample_id"],int(truth[i]),int(top[i,1,0]),int(top[i,0,0]),
                                bool(overlap[i]),int(rows[i]["normalized_length"]),int(rows[i]["effective_length"]))
               for i in np.flatnonzero(flag)]
        boot=paired_bootstrap(pairs,235,scope,replicates=2000)
        for i,(acc,f1) in enumerate(boot.pop("differences_pp")):
            boot_rows.append(dict(scope=scope,replicate=i,accuracy_delta_pp=acc,macro_f1_delta_pp=f1))
        for name,val in boot["metrics"].items():
            intervals.append(dict(scope=scope,metric=name,replicates=2000,int8_b=val["transformer"],fp32=val["fasttext"],
                                  difference_pp=val["difference_pp"],lower_pp=val["lower_pp"],upper_pp=val["upper_pp"]))
        print(scope,d,flush=True)
    for name,data in (("global_metrics.csv",metrics),("per_language_metrics.csv",languages),
                      ("per_language_differences.csv",diffs),("paired_changes.csv",paired),
                      ("paired_intervals.csv",intervals),("bootstrap_differences.csv",boot_rows)):
        write_csv(public/name,data)
    write_json(public/"provenance.json",dict(preparation=prep,execution=runtime,bootstrap=dict(generator="PCG64",
               seeds=[[2026,0],[2026,1]],replicates=2000,quantile="linear",numpy=np.__version__),
               selection_changed=False,official_passes_per_model=1,non_overlap_reused_official=True))
    private=work/"paired_predictions.csv"
    write_csv(private,[dict(**r,fp32_top5=" ".join(map(str,top[i,0])),int8_b_top5=" ".join(map(str,top[i,1])))
                      for i,r in enumerate(rows)])
    files=[*sorted(public.iterdir()),private]
    manifest=[dict(path=("aggregate/" if p.parent==public else "private/")+p.name,**fingerprint(p)) for p in files]
    with ZipFile(result,"x",compression=ZIP_DEFLATED) as z:
        for p,r in zip(files,manifest,strict=True):z.write(p,r["path"])
        z.writestr("integrity_manifest.json",json.dumps(dict(files=manifest),indent=2)+"\n")
    with ZipFile(result) as z:
        require(z.testzip() is None,"Audit ZIP CRC failure")
        for r in manifest: require(hashlib.sha256(z.read(r["path"])).hexdigest()==r["sha256"],"Audit member mismatch")
    sha=sha256_file(result)
    result.with_name(result.name+".sha256").write_text(f"{sha}  {result.name}\n",encoding="utf-8")
    write_json(public/"audit_manifest.json",dict(archive=result.name,sha256=sha,files=manifest))
    write_json(public/"integrity_manifest.json",dict(files=[dict(path=p.name,**fingerprint(p)) for p in sorted(public.iterdir())]))
    print("External audit:",result,sha,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    for arg in ("wili","bundle","e06","out"):p.add_argument(arg,type=Path)
    p.add_argument("--authorize-held-out",action="store_true",required=True)
    a=sub.add_parser("audit")
    for arg in ("work","predictions","result","public"):a.add_argument(arg,type=Path)
    args=parser.parse_args()
    if args.action=="prepare":prepare(args.wili,args.bundle,args.e06,args.out)
    else:audit(args.work,args.predictions,args.result,args.public)
