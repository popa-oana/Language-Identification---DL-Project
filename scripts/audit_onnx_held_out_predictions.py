"""Read-only independent verification of the private ONNX held-out audit archive."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from evaluate_onnx_held_out import ROOT, LABELS, METRICS, FREEZE_SHA, E06_SHA, fingerprint
from language_identification.preprocessing.labels import LanguageLabelEncoder
from audit_diacritic_robustness import require, verify_inventory, check_table, records


def verify(archive, historical, output):
    digest=fingerprint(archive)["sha256"]
    require(archive.with_name(archive.name+".sha256").read_text().split()==[digest,archive.name],"Sidecar mismatch")
    labels=LanguageLabelEncoder.load(LABELS).id_to_label
    with ZipFile(archive) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and z.testzip() is None,"Archive CRC or duplicate")
        manifest=json.loads(z.read("integrity_manifest.json"))["files"]
        verify_inventory(manifest,set(names)-{"integrity_manifest.json"},z.read)
        provenance=json.loads(z.read("aggregate/provenance.json"))
        prep=provenance["preparation"];runtime=provenance["execution"]
        require(prep["e05_freeze"]["sha256"]==FREEZE_SHA and prep["e06_archive"]["sha256"]==E06_SHA,
                "Freeze/runtime provenance mismatch")
        require(runtime["samples"]==117500 and provenance["official_passes_per_model"]==1 and
                provenance["non_overlap_reused_official"] and not provenance["selection_changed"],"Scope mismatch")
        for path,ref in prep["sources"].items():
            require(fingerprint(ROOT/path)==ref,"Source code changed")
        rows=records(z.read("private/paired_predictions.csv"))
        require(len(rows)==117500,"Official prediction count")
        historical_sha=fingerprint(historical)["sha256"]
        require(historical_sha=="56f88120e8d05339d07d45a24094ea865d26a3ed8d4428b3a97ee89ac8772d08",
                "Historical held-out source mismatch")
        with ZipFile(historical) as old:
            prior=records(old.read("held-out-run001/paired_predictions.csv"))
        fields=("sample_id","true_label_id","overlaps_official_training","normalized_length","effective_length")
        require(len(prior)==len(rows) and all(all(a[k]==b[k] for k in fields)
                for a,b in zip(rows,prior,strict=True)),"Historical source order/labels/length mismatch")
        for row in rows:
            for field in ("fp32_top5","int8_b_top5"):
                top=tuple(map(int,row[field].split()))
                require(len(top)==len(set(top))==5 and all(0<=c<235 for c in top),"Invalid Top-5")
                row[field]=top
        aggregates=[];langs=[];deltas=[];pairwise=[]
        for scope,subset in (("official",rows),("non_overlap",[r for r in rows if r["overlaps_official_training"]=="False"])):
            n=len(subset);require(n==(117500 if scope=="official" else 114353),"Scope count")
            support=Counter(int(r["true_label_id"]) for r in subset)
            per_model={};overall={}
            for name,key in (("FP32","fp32_top5"),("INT8 B","int8_b_top5")):
                hits=Counter();counts=Counter()
                for r in subset:
                    c=int(r["true_label_id"]);p=r[key][0]
                    counts[p]+=1
                    if c==p:hits[c]+=1
                per_model[name]=[]
                for c in range(235):
                    tp=hits[c];fp=counts[c]-tp;fn=support[c]-tp
                    precision=tp/counts[c] if counts[c] else 0.0
                    recall=tp/support[c] if support[c] else 0.0
                    f1=2*tp/(support[c]+counts[c]) if support[c]+counts[c] else 0.0
                    item=dict(scope=scope,model=name,class_id=c,language=labels[c],support=support[c],
                              true_positives=tp,false_positives=fp,false_negatives=fn,
                              precision=precision,recall=recall,f1=f1)
                    per_model[name].append(item);langs.append(item)
                overall[name]=dict(scope=scope,model=name,samples=n,accuracy=sum(hits.values())/n,
                    macro_f1=sum(r["f1"] for r in per_model[name])/235,
                    macro_precision=sum(r["precision"] for r in per_model[name])/235,
                    macro_recall=sum(r["recall"] for r in per_model[name])/235)
                aggregates.append(overall[name])
            changes=Counter();disagreements=Counter();top1=top5=0
            for r in subset:
                a,b=r["fp32_top5"],r["int8_b_top5"]; c=int(r["true_label_id"])
                top1+=a[0]==b[0];top5+=set(a)==set(b)
                disagreements[c]+=a[0]!=b[0]
                changes[a[0]==c,b[0]==c]+=1
            pairwise.append(dict(scope=scope,samples=n,top1_agreement_count=top1,top5_set_agreement_count=top5,
                both_correct=changes[True,True],fp32_only_correct=changes[True,False],
                int8_b_only_correct=changes[False,True],both_wrong=changes[False,False],
                **{f"{k}_delta_pp":100*(overall["INT8 B"][k]-overall["FP32"][k]) for k in METRICS}))
            for c,(a,b) in enumerate(zip(per_model["FP32"],per_model["INT8 B"],strict=True)):
                deltas.append(dict(scope=scope,class_id=c,language=labels[c],support=support[c],
                    prediction_disagreements=disagreements[c],
                    **{f"{k}_delta_pp":100*(b[k]-a[k]) for k in ("precision","recall","f1")}))
        for filename,expected,keys in (("global_metrics.csv",aggregates,("scope","model")),
                ("per_language_metrics.csv",langs,("scope","model","class_id")),
                ("per_language_differences.csv",deltas,("scope","class_id")),
                ("paired_changes.csv",pairwise,("scope",))):
            check_table(records(z.read("aggregate/"+filename)),expected,keys)
        import numpy as np
        replicates=records(z.read("aggregate/bootstrap_differences.csv"))
        intervals=records(z.read("aggregate/paired_intervals.csv"))
        require(len(replicates)==4000 and len(intervals)==4,"Bootstrap count")
        for row in intervals:
            subset=[r for r in replicates if r["scope"]==row["scope"]]
            require([int(r["replicate"]) for r in subset]==list(range(2000)),"Bootstrap order")
            column="accuracy_delta_pp" if row["metric"]=="accuracy" else "macro_f1_delta_pp"
            bounds=np.quantile([float(r[column]) for r in subset],[.025,.975],method="linear")
            require(np.allclose(bounds,[float(row["lower_pp"]),float(row["upper_pp"])],rtol=0,atol=1e-12),"Interval mismatch")
            expected=next(r for r in pairwise if r["scope"]==row["scope"])[column]
            require(math.isclose(float(row["difference_pp"]),expected,abs_tol=1e-12,rel_tol=0),"Observed difference mismatch")
    result=dict(archive_sha256=digest,verified_members=len(manifest),historical_archive_sha256=historical_sha,
                historical_alignment_rows=len(rows),global_rows=len(aggregates),language_rows=len(langs),
                difference_rows=len(deltas),paired_rows=len(pairwise),bootstrap_replicates=len(replicates),
                interval_rows=len(intervals),numeric_absolute_tolerance=1e-12,inference_performed=False)
    with output.open("x",encoding="utf-8",newline="\n") as f:json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("historical",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();verify(a.archive,a.historical,a.output)
