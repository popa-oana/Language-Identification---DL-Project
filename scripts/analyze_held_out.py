"""Stage 6.15 descriptive analysis of archived paired predictions (E03).

No model, raw text, inference or training is used. Write a new output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from language_identification.evaluation.held_out import load_freeze

MODELS = ("transformer", "fasttext")
SCOPES = ("official", "non_overlap")
METRICS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
COLORS = ("#176B87", "#B55422")
SCOPE_NAMES = {"official": "Official", "non_overlap": "Non-overlap"}
MODEL_NAMES = {"transformer": "Transformer", "fasttext": "FastText"}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def verify_entry(path: Path, entry: dict) -> None:
    if path.stat().st_size != entry["size_bytes"] or sha(path) != entry["sha256"]:
        raise ValueError(f"Fingerprint mismatch: {path}")


def load_sources(root: Path, archive: Path) -> tuple:
    """Verify source archive, approved mapping, evaluator and aggregate files."""
    freeze = load_freeze(root)
    run = root / "results/held_out/run001"
    source = read_json(run / "source_archive.json")
    manifest = read_json(run / "source_run_manifest.json")
    provenance = manifest["provenance"]
    verify_entry(archive, source)
    if sha(root / "results/fasttext/metadata/held_out_freeze_manifest.json") != provenance["freeze_sha256"]:
        raise ValueError("Run freeze mismatch.")
    if (provenance["model_identities"]["transformer"] != freeze["transformer"]["approved_reference"]["artifact"]
            or provenance["model_identities"]["fasttext"] != freeze["fasttext"]["artifact"]):
        raise ValueError("Run model identity mismatch.")
    for path, digest in {**provenance["code_sha256"], "scripts/evaluate_held_out.py": provenance["entrypoint_sha256"]}.items():
        if sha(root / path) != digest:
            raise ValueError(f"Evaluator fingerprint mismatch: {path}")
    with zipfile.ZipFile(archive) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip() is not None:
            raise ValueError("Invalid source archive.")
        if z.read("held-out-run001/run_manifest.json") != (run / "source_run_manifest.json").read_bytes():
            raise ValueError("Source run manifest differs from the original.")
        if z.read("held-out-execution-started.json") != (run / "held_out_execution_started.json").read_bytes():
            raise ValueError("Execution marker differs from the original.")
        predictions = None
        for item in manifest["artifacts"]:
            data = z.read("held-out-run001/" + item["path"])
            if len(data) != item["size_bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Archive member mismatch: {item['path']}")
            if item["path"] == "paired_predictions.csv":
                predictions = pd.read_csv(io.BytesIO(data), keep_default_na=False, dtype={"overlaps_official_training": str, "true_language": str})
            else:
                verify_entry(run / item["path"], item)
        if predictions is None:
            raise ValueError("Archived predictions missing.")
    labels = read_json(root / "results/preprocessing/full/label_encoder.json")["id_to_label"]
    overlap = pd.read_csv(root / "data/splits/test_overlap_manifest.csv", keep_default_na=False, dtype=str)
    if len(labels) != 235 or len(predictions) != 117500 or not predictions.sample_id.is_unique:
        raise ValueError("Unexpected fixed class or sample count.")
    expected_ids = [f"test:{i:06d}" for i in range(1, 117501)]
    if predictions.sample_id.tolist() != expected_ids or not overlap.sample_id.is_unique:
        raise ValueError("Noncanonical prediction IDs.")
    flags = predictions.overlaps_official_training
    if not flags.isin(["True", "False"]).all() or flags.tolist() != overlap.set_index("sample_id").loc[expected_ids, "overlaps_official_training"].tolist():
        raise ValueError("Overlap flags differ from the fixed manifest.")
    for col in ("true_label_id", "transformer_label_id", "fasttext_label_id"):
        if predictions[col].dtype.kind not in "iu" or not predictions[col].between(0, len(labels)-1).all():
            raise ValueError(f"Invalid class IDs: {col}")
    if predictions.true_language.tolist() != [labels[i] for i in predictions.true_label_id]:
        raise ValueError("Invalid true label mapping.")
    if sum(flags == "False") != 114353:
        raise ValueError("Non-overlap count mismatch.")
    return predictions, labels, run, manifest, source


def matrix(true: np.ndarray, predicted: np.ndarray, classes: int) -> np.ndarray:
    """Count true rows and predicted columns in the complete fixed class space."""
    return np.bincount(true * classes + predicted, minlength=classes**2).reshape(classes, classes)


def scores(counts: np.ndarray) -> tuple[dict, dict]:
    """Fixed-class precision, recall and F1, defining zero divisions as zero."""
    tp, support, predicted = counts.diagonal(), counts.sum(axis=1), counts.sum(axis=0)
    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(b, dtype=float), where=b != 0)
    precision, recall, f1 = divide(tp, predicted), divide(tp, support), divide(2*tp, support+predicted)
    return ({"accuracy": tp.sum()/support.sum(), "macro_f1": f1.mean(), "macro_precision": precision.mean(), "macro_recall": recall.mean()},
            {"support": support, "true_positives": tp, "false_positives": predicted-tp, "false_negatives": support-tp,
             "precision": precision, "recall": recall, "f1": f1})


def outcome_counts(true, a, b) -> dict[str, np.ndarray]:
    """Exhaustive paired outcomes, including agreed and distinct wrong labels."""
    ca, cb = true == a, true == b
    return {"both_correct": ca & cb, "transformer_only": ca & ~cb, "fasttext_only": ~ca & cb,
            "both_wrong_same_label": ~ca & ~cb & (a == b), "both_wrong_different_labels": ~ca & ~cb & (a != b)}


def compare_scope(frame, labels, scope, run):
    """Reconcile derived counts and scores against the integrated approved run."""
    count = len(labels)
    true = frame.true_label_id.to_numpy()
    mats, metrics, per = {}, {}, {}
    summary = read_json(run / scope / "summary.json")
    if len(frame) != summary["samples"]:
        raise ValueError("Scope sample count mismatch.")
    for model in MODELS:
        mat = matrix(true, frame[f"{model}_label_id"].to_numpy(), count)
        overall, pc = scores(mat)
        saved = pd.read_csv(run / scope / f"{model}_confusion.csv", keep_default_na=False, dtype={"true_language": str})
        if saved.true_language.tolist() != labels or saved.columns[1:].tolist() != labels:
            raise ValueError("Saved confusion axes differ from encoder.")
        np.testing.assert_array_equal(mat, saved.iloc[:, 1:].to_numpy())
        saved_pc = pd.read_csv(run / scope / f"{model}_per_language.csv", dtype={"language": str}, keep_default_na=False)
        if saved_pc.language.tolist() != labels or saved_pc.class_id.tolist() != list(range(count)):
            raise ValueError("Saved per-language order differs from encoder.")
        for key in pc:
            np.testing.assert_allclose(pc[key], saved_pc[key], atol=1e-14, rtol=0)
        for key in METRICS:
            np.testing.assert_allclose(overall[key], summary["models"][model][key], atol=1e-14, rtol=0)
        mats[model], metrics[model], per[model] = mat, overall, pc
    paired = pd.read_csv(run / scope / "paired_differences.csv").set_index("metric")
    reps = pd.read_csv(run / scope / "bootstrap_differences.csv")
    if len(reps) != 2000 or reps.replicate.tolist() != list(range(2000)):
        raise ValueError("Unexpected bootstrap replicate inventory.")
    for metric in ("accuracy", "macro_f1"):
        row = paired.loc[metric]
        np.testing.assert_allclose([row.transformer, row.fasttext, row.difference_pp],
                                   [metrics[MODELS[0]][metric], metrics[MODELS[1]][metric], 100*(metrics[MODELS[0]][metric]-metrics[MODELS[1]][metric])], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.quantile(reps[f"{metric}_pp"], [.025, .975], method="linear"), [row.lower_pp, row.upper_pp], atol=1e-12, rtol=0)
    # Validate saved rankings in the original deterministic ordering.
    for model in MODELS:
        for kind in ("directed", "unordered"):
            rows = []
            for i, x in enumerate(labels):
                for j, y in enumerate(labels):
                    if i == j or (kind == "unordered" and x >= y):
                        continue
                    n = mats[model][i, j] + (mats[model][j, i] if kind == "unordered" else 0)
                    if n:
                        rows.append((x, y, int(n)))
            expected = sorted(rows, key=lambda x: (-x[2], x[0], x[1]))[:20]
            saved = pd.read_csv(run / scope / f"{model}_top20_{kind}.csv", keep_default_na=False, dtype={"first_language": str, "second_language": str})
            assert list(saved.itertuples(index=False, name=None)) == expected
    outcomes = outcome_counts(true, frame.transformer_label_id.to_numpy(), frame.fasttext_label_id.to_numpy())
    assert np.all(sum(x.astype(int) for x in outcomes.values()) == 1)
    return mats, metrics, per, paired, outcomes


def write_table(out: Path, name: str, rows) -> pd.DataFrame:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(out / "tables" / f"{name}.csv", index=False, lineterminator="\n", float_format="%.15g")
    return df


def analyze(data, labels, run, manifest, out):
    results, overall, languages, distributions, wins, outcomes, errors, pairs, changes = {}, [], [], [], [], [], [], [], []
    agreement, top_pairs = [], []
    for scope in SCOPES:
        frame = data if scope == "official" else data[data.overlaps_official_training == "False"]
        mats, metrics, per, paired, flags = compare_scope(frame, labels, scope, run)
        results[scope] = (mats, metrics, per, flags)
        for metric in METRICS:
            row = {"scope": scope, "metric": metric, "samples": len(frame), **{m: metrics[m][metric] for m in MODELS},
                   "difference_pp": 100*(metrics[MODELS[0]][metric]-metrics[MODELS[1]][metric])}
            if metric in paired.index:
                row.update(lower_pp=paired.loc[metric, "lower_pp"], upper_pp=paired.loc[metric, "upper_pp"], replicates=2000)
            overall.append(row)
        true = frame.true_label_id.to_numpy()
        grouped = {k: np.bincount(true[v], minlength=len(labels)) for k, v in flags.items()}
        for key, values in flags.items():
            n = int(values.sum())
            outcomes.append({"scope": scope, "outcome": key, "count": n, "share": n/len(frame)})
        both_correct=int(flags["both_correct"].sum()); both_wrong=int(flags["both_wrong_same_label"].sum()+flags["both_wrong_different_labels"].sum())
        same=int((frame.transformer_label_id==frame.fasttext_label_id).sum())
        agreement.append({"scope":scope,"samples":len(frame),"both_correct":both_correct,"both_wrong":both_wrong,
                          "transformer_only":int(flags["transformer_only"].sum()),"fasttext_only":int(flags["fasttext_only"].sum()),
                          "same_prediction":same,"different_prediction":len(frame)-same,"agreement_share":same/len(frame)})
        for i, label in enumerate(labels):
            row = {"scope": scope, "class_id": i, "language": label, "support": int(per[MODELS[0]]["support"][i])}
            for model in MODELS:
                for key in ("true_positives", "false_positives", "false_negatives", "precision", "recall", "f1"):
                    row[f"{model}_{key}"] = per[model][key][i]
            for metric in ("precision", "recall", "f1"):
                delta = row[f"transformer_{metric}"] - row[f"fasttext_{metric}"]
                row[f"{metric}_difference_pp"] = 100*delta
                row[f"{metric}_winner"] = "tie" if abs(delta) < 1e-14 else MODELS[int(delta < 0)]
            row.update({key: int(values[i]) for key, values in grouped.items()})
            languages.append(row)
        for metric in ("precision", "recall", "f1"):
            for model in MODELS:
                x = per[model][metric]
                distributions.append({"scope": scope, "model": model, "metric": metric, "languages": len(labels),
                                      "mean": x.mean(), "std_population": x.std(), "min": x.min(), "q25": np.quantile(x,.25),
                                      "median": np.median(x), "q75": np.quantile(x,.75), "max": x.max(), "below_0_8": int(sum(x<.8)), "at_least_0_9": int(sum(x>=.9))})
            d = per[MODELS[0]][metric]-per[MODELS[1]][metric]
            wins.append({"scope": scope, "metric": metric, "transformer_wins": int(sum(d>1e-14)), "fasttext_wins": int(sum(d< -1e-14)), "ties": int(sum(abs(d)<=1e-14))})
        for model in MODELS:
            support = per[model]["support"]
            for order, key in (("count", per[model]["false_negatives"]), ("rate", 1-per[model]["recall"])):
                ranking = sorted(range(len(labels)), key=lambda i: (-key[i], labels[i]))[:20]
                for rank, i in enumerate(ranking,1):
                    errors.append({"scope": scope, "model": model, "ranking": order, "rank": rank, "language": labels[i], "support": support[i],
                                   "errors": per[model]["false_negatives"][i], "error_rate": 1-per[model]["recall"][i]})
        a,b = mats[MODELS[0]], mats[MODELS[1]]
        support = a.sum(axis=1)
        delta = a-b
        norm = 100*delta/support[:, None]
        for kind, values in (("count", delta), ("row_rate_pp", norm)):
            df = pd.DataFrame(values, columns=labels); df.insert(0,"true_language",labels)
            write_table(out, f"{scope}_confusion_delta_{kind}",df)
        for kind in ("directed", "unordered"):
            local = []
            for i, x in enumerate(labels):
                for j, y in enumerate(labels):
                    if i==j or (kind=="unordered" and x>=y): continue
                    ca=a[i,j]+(a[j,i] if kind=="unordered" else 0); cb=b[i,j]+(b[j,i] if kind=="unordered" else 0)
                    if ca or cb:
                        local.append({"scope": scope, "kind": kind, "first_language": x, "second_language": y, "transformer_count": int(ca), "fasttext_count": int(cb), "difference_count": int(ca-cb),
                                      "combined_count": int(ca+cb)})
            pairs.extend(sorted(local,key=lambda r:(-r["combined_count"],r["first_language"],r["second_language"])))
            for model, sign in (("transformer",1),("fasttext",-1)):
                ranked=sorted((r for r in local if r[f"{model}_count"]>0),key=lambda r:(-r[f"{model}_count"],r["first_language"],r["second_language"]))[:20]
                top_pairs.extend(dict(r, ranked_model=model, rank=i) for i,r in enumerate(ranked,1))
                ranking=sorted((r for r in local if sign*r["difference_count"]>0),key=lambda r:(-sign*r["difference_count"],r["first_language"],r["second_language"]))[:20]
                changes.extend(dict(r, more_confusions=model, rank=i) for i,r in enumerate(ranking,1))
    tables = {"overall_metrics":overall,"per_language":languages,"performance_distribution":distributions,"language_wins":wins,
              "paired_outcomes":outcomes,"paired_agreement_summary":agreement,"top_error_languages":errors,"confusion_pairs":pairs,"top_confusion_pairs":top_pairs,"top_confusion_changes":changes}
    for name, rows in tables.items(): tables[name] = write_table(out,name,rows)
    # Difference between the nested scopes, plus excluded examples as a descriptive stratum.
    overlap=[]; excluded=data[data.overlaps_official_training=="True"]
    for model in MODELS:
        x,y=results["official"][1][model],results["non_overlap"][1][model]
        z,_=scores(matrix(excluded.true_label_id.to_numpy(),excluded[f"{model}_label_id"].to_numpy(),len(labels)))
        for metric in METRICS:
            overlap.append({"model":model,"metric":metric,"official":x[metric],"non_overlap":y[metric],"non_overlap_minus_official_pp":100*(y[metric]-x[metric]),"excluded_overlap":z[metric],"excluded_samples":len(excluded),"excluded_classes_with_support":excluded.true_label_id.nunique()})
    tables["overlap_effect"]=write_table(out,"overlap_effect",overlap)
    a=tables["per_language"].query('scope == "official"').set_index("language"); b=tables["per_language"].query('scope == "non_overlap"').set_index("language")
    change=pd.DataFrame({"language":labels,"official_support":a.support.to_numpy(),"non_overlap_support":b.support.to_numpy(),"removed":(a.support-b.support).to_numpy()})
    for model in MODELS:
        for metric in ("precision","recall","f1"):
            change[f"{model}_{metric}_change_pp"]=100*(b[f"{model}_{metric}"]-a[f"{model}_{metric}"]).to_numpy()
    tables["overlap_per_language"]=write_table(out,"overlap_per_language",change)
    prov=manifest["provenance"]; efficiency=[]
    for model in MODELS:
        for batch, item in prov["efficiency"]["models"][model].items():
            efficiency.append({"model":model,"batch_size":int(batch),"examples_per_second":item["examples_per_second"],"median_ms":item.get("median_ms"),"p95_ms":item.get("p95_ms"),"mean_pass_seconds":np.mean(item["pass_seconds"]),"sample_std_pass_seconds":np.std(item["pass_seconds"],ddof=1),"timed_passes":len(item["pass_seconds"]),"cohort_samples":len(prov["efficiency"]["cohort_ids"])})
    tables["efficiency"]=write_table(out,"efficiency",efficiency)
    sizes=[]
    for model in MODELS:
        ref=prov["model_identities"][model]; components=[("training_checkpoint" if model=="transformer" else "native_model",ref["size_bytes"],ref["sha256"])]
        for item in prov["required_inference_assets"]:
            if model=="transformer" or item["path"].endswith("label_encoder.json"):
                components.append((Path(item["path"]).name,item["size_bytes"],item["sha256"]))
        for component,n,h in components: sizes.append({"model":model,"component":component,"bytes":n,"mib":n/2**20,"sha256":h})
    tables["artifact_sizes"]=write_table(out,"artifact_sizes",sizes)
    return results,tables


def figures(out, results, tables, labels):
    """Export paired PNG/PDF figures with deterministic metadata."""
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "pdf.fonttype":42, "figure.dpi":110,
                         "axes.labelsize":10, "axes.titlesize":11, "legend.fontsize":9})
    def save(fig, name):
        fig.savefig(out/"figures"/(name+".png"),dpi=300,bbox_inches="tight",metadata={"Software":"Stage 6.15"})
        fig.savefig(out/"figures"/(name+".pdf"),bbox_inches="tight",metadata={"Creator":"Stage 6.15", "CreationDate":None, "ModDate":None})
        plt.close(fig)
    # Absolute aggregate scores, with zero baseline and full-scale axes.
    fig, axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained",sharey=True)
    for ax,scope in zip(axes,SCOPES):
        rows=tables["overall_metrics"].query('scope == @scope'); x=np.arange(4)
        for i,model in enumerate(MODELS):
            bars=ax.bar(x+(i-.5)*.36,100*rows[model],.36,color=COLORS[i],label=MODEL_NAMES[model]); ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
        ax.set(xticks=x,xticklabels=["Accuracy","Macro-F1","Macro\nprecision","Macro\nrecall"],ylim=(0,106),title=SCOPE_NAMES[scope]); ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
    axes[0].set_ylabel("Score (%)"); handles, legend_labels=axes[0].get_legend_handles_labels();fig.legend(handles,legend_labels,loc="outside upper center",ncols=2,frameon=False)
    save(fig,"01_aggregate_scores")
    fig, ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    rows=tables["overall_metrics"].dropna(subset=["lower_pp"]); y=np.arange(len(rows))[::-1]
    for i,(_, row) in enumerate(rows.iterrows()):
        ax.errorbar(row.difference_pp,y[i],xerr=[[row.difference_pp-row.lower_pp],[row.upper_pp-row.difference_pp]],fmt="o",capsize=4,color=COLORS[0] if row.scope=="official" else COLORS[1]); ax.text(row.upper_pp+.08,y[i],f"{row.difference_pp:.3f}",va="center",fontsize=9)
    ax.axvline(0,color="black",ls="--",lw=1); ax.set(yticks=y,yticklabels=[f"{SCOPE_NAMES[r.scope]} | {r.metric.replace('_',' ').title()}" for _,r in rows.iterrows()],xlabel="Transformer minus FastText (percentage points)",xlim=(-6.2,.25)); ax.grid(axis="x",alpha=.25);ax.set_title("Paired differences and pointwise 95% bootstrap intervals")
    save(fig,"02_paired_intervals")
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for col,scope in enumerate(SCOPES):
        rows=tables["per_language"].query('scope == @scope'); ax=axes[0,col]
        for i,m in enumerate(MODELS): ax.step(100*np.sort(rows[f"{m}_f1"]),np.arange(1,len(rows)+1)/len(rows),where="post",color=COLORS[i],label=MODEL_NAMES[m])
        ax.set(xlabel="Per-language F1 (%)",ylabel="Cumulative fraction of languages",title=SCOPE_NAMES[scope],xlim=(0,100),ylim=(0,1.02)); ax.grid(alpha=.2); ax.legend(frameon=False,loc="upper left")
        ax=axes[1,col]; ax.scatter(100*rows.transformer_f1,100*rows.fasttext_f1,s=14,alpha=.65,c=COLORS[0],edgecolors="none"); ax.plot([0,100],[0,100],"--",color="0.5",lw=1); ax.set(xlabel="Transformer F1 (%)",ylabel="FastText F1 (%)",xlim=(0,102),ylim=(0,102)); ax.set_aspect("equal"); ax.grid(alpha=.18)
    save(fig,"03_per_language_f1_distribution")
    fig,axes=plt.subplots(1,2,figsize=(10,5.7),layout="constrained",sharex=True)
    for ax,scope in zip(axes,SCOPES):
        rows=tables["per_language"].query('scope == @scope').sort_values(["f1_difference_pp","language"])
        chosen=pd.concat([rows[rows.f1_difference_pp<0].head(8), rows[rows.f1_difference_pp>0].tail(8)]).sort_values("f1_difference_pp")
        ax.barh(chosen.language,chosen.f1_difference_pp,color=[COLORS[int(x<0)] for x in chosen.f1_difference_pp]); ax.axvline(0,color="0.2",lw=.8); ax.set(title=SCOPE_NAMES[scope],xlabel="Transformer minus FastText F1 (pp)"); ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    save(fig,"04_largest_language_advantages")
    fig,ax=plt.subplots(figsize=(10,3.2),layout="constrained")
    keys=["both_correct","transformer_only","fasttext_only","both_wrong_same_label","both_wrong_different_labels"]
    palette=["#40916C",COLORS[0],COLORS[1],"#694C86","#A3A3A3"]
    for i,scope in enumerate(SCOPES):
        rows=tables["paired_outcomes"].query('scope == @scope').set_index("outcome"); left=0
        for j,key in enumerate(keys):
            val=100*rows.loc[key,"share"]; ax.barh(i,val,left=left,color=palette[j],label=key.replace("_"," ").capitalize() if i==0 else None)
            if val>=3: ax.text(left+val/2,i,f"{val:.1f}%",ha="center",va="center",fontsize=8,color="white" if j!=4 else "black")
            left+=val
    ax.set(yticks=[0,1],yticklabels=[SCOPE_NAMES[s] for s in SCOPES],xlim=(0,100),xlabel="Share of paired observations (%)",title="Paired correctness and error agreement"); ax.invert_yaxis();ax.legend(loc="upper center",bbox_to_anchor=(.5,-.35),ncols=3,frameon=False)
    save(fig,"05_paired_outcomes")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for i,m in enumerate(MODELS):
        x=tables["overlap_effect"].query('model == @m'); ax.bar(np.arange(4)+(i-.5)*.34,x.non_overlap_minus_official_pp,.34,color=COLORS[i],label=MODEL_NAMES[m])
    ax.axhline(0,color="0.2",lw=.8); ax.set(xticks=np.arange(4),xticklabels=["Accuracy","Macro-F1","Macro precision","Macro recall"],ylabel="Non-overlap minus Official (pp)",title="Descriptive effect of excluding normalized overlap");ax.legend(frameon=False);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    save(fig,"06_overlap_effect")
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),layout="constrained")
    for i,scope in enumerate(SCOPES):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]; rows=tables["top_error_languages"].query('scope == @scope and model == @model and ranking == "rate"').head(10).iloc[::-1]; ax.barh(rows.language,100*rows.error_rate,color=COLORS[j]); ax.set(xlabel="False-negative rate (%)",title=f"{SCOPE_NAMES[scope]} | {MODEL_NAMES[model]}",xlim=(0,100)); ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    save(fig,"07_highest_language_error_rates")
    # Same focused labels and symmetric scale in both panels. Select by absolute
    # Official off-diagonal count difference; no inference or tuning follows.
    mats=results["official"][0]; d=mats[MODELS[0]]-mats[MODELS[1]]
    rank=sorted(((i,j) for i in range(len(labels)) for j in range(len(labels)) if i!=j),key=lambda ij:(-abs(d[ij]),labels[ij[0]],labels[ij[1]]))
    selected=[]
    for i,j in rank:
        for k in (i,j):
            if k not in selected: selected.append(k)
        if len(selected)>=12: break
    selected=sorted(selected); names=[labels[i] for i in selected]
    images=[]
    for scope in SCOPES:
        mats=results[scope][0]; diff=100*(mats[MODELS[0]]-mats[MODELS[1]])/mats[MODELS[0]].sum(axis=1)[:,None]; np.fill_diagonal(diff,np.nan); images.append(diff[np.ix_(selected,selected)])
    lim=max(np.nanmax(np.abs(x)) for x in images); fig,axes=plt.subplots(1,2,figsize=(11,6),layout="constrained")
    for ax,scope,img in zip(axes,SCOPES,images):
        im=ax.imshow(img,cmap="RdBu",vmin=-lim,vmax=lim);ax.set(xticks=range(len(names)),xticklabels=names,yticks=range(len(names)),yticklabels=names,title=SCOPE_NAMES[scope],xlabel="Predicted language",ylabel="True language");ax.tick_params(axis="x",labelrotation=50)
    fig.colorbar(im,ax=axes,shrink=.75,label="Transformer minus FastText (row rate, pp)");fig.suptitle("Confusion differences for selected high-change languages")
    save(fig,"08_confusion_differences")
    fig,axes=plt.subplots(1,3,figsize=(11,4),layout="constrained")
    specs=[("median_ms",1,"Batch 1 median latency (ms)"),("examples_per_second",1,"Batch 1 throughput (examples/s)"),("examples_per_second",32,"Batch 32 throughput (examples/s)")]
    for ax,(metric,batch,title) in zip(axes,specs):
        rows=tables["efficiency"].query('batch_size == @batch').set_index("model"); vals=[rows.loc[m,metric] for m in MODELS]; bars=ax.bar(["Transformer","FastText"],vals,color=COLORS); ax.bar_label(bars,fmt="%.2f",padding=2,fontsize=9);ax.set_ylim(0,max(vals)*1.22);ax.set_title(title,fontsize=10);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True);ax.tick_params(axis="x",labelsize=9)
    save(fig,"09_cpu_efficiency")
    # Display the two source binary sizes, never claim a deployment compression ratio.
    fig,ax=plt.subplots(figsize=(7,3.4),layout="constrained")
    rows=tables["artifact_sizes"].query('component in ["training_checkpoint", "native_model"]'); bars=ax.bar(["Transformer\ntraining checkpoint","FastText\nnative model"],rows.mib,color=COLORS);ax.bar_label(bars,fmt="%.2f MiB",padding=3);ax.set(ylim=(0,rows.mib.max()*1.20),ylabel="Serialized artifact size (MiB)",title="Recorded source binaries (different serialization contents)");ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    save(fig,"10_artifact_sizes")
    # Compact publication-ready table, in addition to the machine-readable CSVs.
    fig,ax=plt.subplots(figsize=(10,3.3),layout="constrained");ax.axis("off")
    cells=[]
    for scope in SCOPES:
        for m in MODELS:
            vals=results[scope][1][m];cells.append([SCOPE_NAMES[scope],MODEL_NAMES[m],*[f"{100*vals[k]:.4f}" for k in METRICS]])
    table=ax.table(cellText=cells,colLabels=["Scope","Model","Accuracy (%)","Macro-F1 (%)","Macro precision (%)","Macro recall (%)"],cellLoc="center",loc="center",colWidths=[.14,.15,.15,.15,.2,.19]);table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.8)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd");cell.set_linewidth(.5)
        if i==0: cell.set_facecolor("#e8eef2");cell.set_text_props(weight="bold")
    ax.set_title("Held-out classification results (fixed 235-class mapping)",fontsize=12,pad=12); save(fig,"11_results_table")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-archive",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args(); out=args.output_dir.resolve()
    if out.exists(): parser.error("Choose a new output directory.")
    data,labels,run,manifest,source=load_sources(ROOT,args.audit_archive)
    out.mkdir(parents=True);(out/"tables").mkdir();(out/"figures").mkdir();(out/"metadata").mkdir()
    results,tables=analyze(data,labels,run,manifest,out);figures(out,results,tables,labels)
    metadata={"stage":"6.15","experiment":"E03","source_archive":source,"source_run_manifest_sha256":sha(run/"source_run_manifest.json"),
              "freeze_sha256":manifest["provenance"]["freeze_sha256"],"source_prediction_fingerprint":next(x for x in manifest["artifacts"] if x["path"]=="paired_predictions.csv"),
              "analysis_script_sha256":sha(Path(__file__)),"base_git_head":manifest["provenance"]["base_git_head"],"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"matplotlib":matplotlib.__version__,"platform":platform.platform(),
              "scope_counts":{"official":117500,"non_overlap":114353,"excluded_overlap":3147},"class_count":235,"difference_direction":"Transformer minus FastText unless explicitly labeled non-overlap minus official","language_tie_tolerance":1e-14,"bootstrap":"Reuse the 2,000 saved replicates per scope; verify percentile intervals; no resampling or inference","raw_text_accessed":False,"inference_executed":False,"training_executed":False}
    (out/"metadata/provenance.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8",newline="\n")
    paths=sorted(p for p in out.rglob("*") if p.is_file()); inventory={"schema_version":1,"artifact_count":len(paths),"artifacts":[{"path":p.relative_to(out).as_posix(),"size_bytes":p.stat().st_size,"sha256":sha(p)} for p in paths]}
    (out/"export_manifest.json").write_text(json.dumps(inventory,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(f"Verified both scopes and exported {len(paths)} artifacts to {out}")


if __name__ == "__main__":
    main()
