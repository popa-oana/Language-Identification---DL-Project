"""E07 post-hoc error analysis from the authorized archived validation predictions."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from audit_diacritic_robustness import (
    ARCHIVE_SHA, ROOT, MODELS, calculate, file_digest, records, require, verify_inventory,
)


def compare_confusions(rows, labels, scope):
    """Directed error counts and newly introduced/resolved errors on matched rows."""
    result = []
    support = Counter(int(r["true_label_id"]) for r in rows)
    for model in MODELS:
        original, stripped, introduced, resolved, persistent = (Counter() for _ in range(5))
        for r in rows:
            true, a, b = (int(r[k]) for k in ("true_label_id", f"{model}_original", f"{model}_stripped"))
            if true != a:
                original[true,a] += 1
            if true != b:
                stripped[true,b] += 1
            if a != b:
                if true != b:
                    introduced[true,b] += 1
                if true != a:
                    resolved[true,a] += 1
            elif true != a:
                persistent[true,a] += 1
        for c,p in sorted(original.keys() | stripped.keys()):
            old,new=original[c,p],stripped[c,p]
            require(old==resolved[c,p]+persistent[c,p] and new==introduced[c,p]+persistent[c,p],
                    "Confusion transitions inconsistent")
            result.append(dict(scope=scope,model=model,true_language=labels[c],predicted_language=labels[p],
                               true_support=support[c],original_count=old,stripped_count=new,
                               delta_count=new-old,introduced_count=introduced[c,p],resolved_count=resolved[c,p],
                               persistent_count=persistent[c,p],original_rate=old/support[c],
                               stripped_rate=new/support[c],delta_rate_pp=100*(new-old)/support[c]))
    return result


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(out, language, confusion):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    colors=("#3377a8","#d08737")
    rows=[r for r in language if r["scope"]=="changed_only"]
    classes=sorted({r["language"] for r in rows},
                   key=lambda lang:(min(r["f1_delta_pp"] for r in rows if r["language"]==lang),lang))[:15]
    fig,ax=plt.subplots(figsize=(9,7),layout="constrained")
    for j,model in enumerate(MODELS):
        vals=[next(r["f1_delta_pp"] for r in rows if r["language"]==lang and r["model"]==model) for lang in classes]
        ax.barh([i+(j-.5)*.35 for i in range(len(classes))],vals,height=.33,color=colors[j])
    ax.set(yticks=range(len(classes)),yticklabels=classes,xlabel="Stripped minus original F1 (percentage points)")
    ax.axvline(0,color="#444",lw=.8);ax.invert_yaxis()
    fig.suptitle("15 languages with largest observed F1 decreases (changed-only)")
    ax.legend(handles=[Patch(color=c,label=m) for c,m in zip(colors,("Transformer","FastText"))],
              loc="upper center",bbox_to_anchor=(.5,-.10),ncol=2,frameon=False)
    for ext in ("png","pdf"):
        fig.savefig(out/f"language_f1_changes_presentation.{ext}",dpi=180,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)
    # New information: directed error increases (not another global-score plot).
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained",sharex=True)
    maximum=max(r["delta_count"] for r in confusion if r["scope"]=="changed_only")
    for ax,model in zip(axes,MODELS):
        subset=[r for r in confusion if r["scope"]=="changed_only" and r["model"]==model and r["delta_count"]>0]
        top=sorted(subset,key=lambda r:(-r["delta_count"],r["true_language"],r["predicted_language"]))[:10]
        names=[f'{r["true_language"]} -> {r["predicted_language"]}' for r in top]
        counts=[r["delta_count"] for r in top]
        bars=ax.barh(names,counts,color=colors[MODELS.index(model)])
        ax.bar_label(bars,padding=3,fontsize=9)
        ax.set_xlim(0,maximum*1.22);ax.invert_yaxis()
        ax.set_title("Transformer" if model=="transformer" else "FastText")
        ax.set_xlabel("Additional errors (net count)")
    fig.suptitle("Largest directed confusion increases after mark removal (changed-only)")
    for ext in ("png","pdf"):
        fig.savefig(out/f"confusion_increases.{ext}",dpi=180,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


def analyze(archive, out):
    require(file_digest(archive)==ARCHIVE_SHA,"E07 archive identity mismatch")
    require(archive.with_name(archive.name+".sha256").read_text().split()[0]==ARCHIVE_SHA,"E07 sidecar mismatch")
    require(not out.exists(),"Choose new output")
    with ZipFile(archive) as z:
        a=json.loads(z.read("audit_manifest.json"))
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"ZIP integrity")
        verify_inventory(a["files"],set(z.namelist())-{"audit_manifest.json"},z.read)
        membership=records(z.read("run/cohort_membership.csv"))
        rows=records(z.read("run/paired_predictions.csv"))
    selected=[r for r in membership if r["eligible"]=="True"]
    require(len(rows)==len(selected)==12056,"Cohort mismatch")
    for r,m in zip(rows,selected,strict=True):
        require(all(r[k]==m[k] for k in ("sample_id","true_label_id","modified","original_points","stripped_points")),
                "Pair membership mismatch")
        r["normalized_length"]=int(m["normalized_length"])
    labels=json.loads((ROOT/"results/preprocessing/full/label_encoder.json").read_bytes())["id_to_label"]
    scopes={"eligible":rows,"changed_only":[r for r in rows if r["modified"]=="True"],
            "eligible_untruncated":[r for r in rows if r["normalized_length"]<=512],
            "changed_only_untruncated":[r for r in rows if r["modified"]=="True" and r["normalized_length"]<=512]}
    agg,lang,paired,_=calculate(rows,labels)
    short=[r for r in rows if r["normalized_length"]<=512]
    sa,sl,sp,_=calculate(short,labels)
    for collection in (sa,sl,sp):
        for r in collection:r["scope"]+="_untruncated"
    agg.extend(sa);lang.extend(sl);paired.extend(sp)
    confusion=[]
    for scope,subset in scopes.items():confusion.extend(compare_confusions(subset,labels,scope))
    top=[]
    for scope in scopes:
        for model in MODELS:
            for field in ("original_count","stripped_count","delta_count"):
                candidates=[r for r in confusion if r["scope"]==scope and r["model"]==model and r[field]>0]
                for i,r in enumerate(sorted(candidates,key=lambda r:(-r[field],r["true_language"],r["predicted_language"]))[:20],1):
                    top.append(dict(ranking=field,rank=i,**r))
    out.mkdir(parents=True)
    for name,data in (("aggregate_metrics.csv",agg),("per_language_metrics.csv",lang),("paired_changes.csv",paired),
                      ("directed_confusions.csv",confusion),("top20_directed.csv",top)):
        write_csv(out/name,data)
    figures(out,lang,confusion)
    summary=dict(archive_sha256=ARCHIVE_SHA,length_rule="original normalized length <= 512 code points, no re-selection",
                 scopes={k:dict(samples=len(v),classes=len({r["true_label_id"] for r in v}),
                                modified=sum(r["modified"]=="True" for r in v)) for k,v in scopes.items()},
                 inference_performed=False,source_sha256=file_digest(Path(__file__)))
    (out/"analysis_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    (out/"integrity_manifest.json").write_text(json.dumps(dict(files=[dict(path=p.name,size_bytes=p.stat().st_size,
              sha256=file_digest(p)) for p in sorted(out.iterdir())]),indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();analyze(a.archive,a.output)
