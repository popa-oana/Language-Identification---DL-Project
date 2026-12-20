"""Audit the archived E07 validation predictions without loading data or models."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA = "1163b66ad4566313aab22c777bf5fdc01defaa9216df854249aec1226cd4539a"
TRANSFER_SHA = "7e09b0c5a6d6017b0b82c72781e7f348cb5560d3e15809ccee901e521b210069"
FREEZE = "results/fasttext/metadata/held_out_freeze_manifest.json"
COHORT = ROOT / "results/diacritic_robustness/cohort_audit001"
MODELS = ("transformer", "fasttext")
CONDITIONS = ("original", "stripped")
FIGURES = tuple(f"{name}.{ext}" for name in
                ("eligible_metrics", "changed_only_metrics", "language_f1_changes")
                for ext in ("png", "pdf"))
PUBLIC = ("cohort_summary.json", "cohort_by_language.csv", "aggregate_metrics.csv",
          "per_language_metrics.csv", "paired_changes.csv", *FIGURES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def check_table(actual, expected, keys):
    """Compare every field, including row identities, independently of CSV order."""
    indexed = {tuple(str(row[key]) for key in keys): row for row in expected}
    require(len(indexed) == len(actual) == len(expected), "Table row count/duplicate")
    for row in actual:
        key = tuple(row[k] for k in keys)
        ref = indexed.pop(key)
        require(row.keys() == ref.keys(), f"Table schema: {key}")
        for field, value in ref.items():
            equal = (math.isclose(float(row[field]), value, rel_tol=0, abs_tol=1e-12)
                     if isinstance(value, float) else row[field] == str(value))
            require(equal, f"Table mismatch: {key}, {field}")
    require(not indexed, "Missing rows")


def verify_inventory(entries, members, read):
    listed = [row["path"] for row in entries]
    require(len(listed) == len(set(listed)) and set(listed) == set(members),
            "Manifest coverage or duplicate mismatch")
    for row in entries:
        path = PurePosixPath(row["path"])
        require(not path.is_absolute() and ".." not in path.parts and
                "\\" not in row["path"] and ":" not in row["path"], "Unsafe path")
        data = read(row["path"])
        require(len(data) == row["size_bytes"] and digest(data) == row["sha256"],
                f"Integrity mismatch: {path}")


def scores(rows, field, support):
    predicted = Counter(int(row[field]) for row in rows)
    hit = Counter(int(row["true_label_id"]) for row in rows
                  if row[field] == row["true_label_id"])
    per_class = {}
    for cls, n in support.items():
        tp = hit[cls]
        per_class[cls] = (tp / predicted[cls] if predicted[cls] else 0.0,
                          tp / n, 2 * tp / (n + predicted[cls]))
    macro = sum(v[2] for v in per_class.values())
    return sum(hit.values()) / len(rows), macro / len(support), macro / 235, per_class


def calculate(predictions, labels):
    aggregate, language, paired, unchanged = [], [], [], {}
    for model in MODELS:
        unchanged[model] = sum(row[f"{model}_original"] != row[f"{model}_stripped"]
                               for row in predictions if row["modified"] == "False")
    for scope in ("eligible", "changed_only"):
        rows = [r for r in predictions if scope == "eligible" or r["modified"] == "True"]
        support = Counter(int(r["true_label_id"]) for r in rows)
        modified = Counter(int(r["true_label_id"]) for r in rows if r["modified"] == "True")
        for model in MODELS:
            base = dict(scope=scope, model=model)
            common = dict(samples=len(rows), modified_samples=sum(modified.values()))
            result = {}
            for condition in CONDITIONS:
                accuracy, macro, all_macro, per_class = scores(rows, f"{model}_{condition}", support)
                result[condition] = (accuracy, macro, per_class)
                aggregate.append(dict(**base, condition=condition, **common,
                                      supported_classes=len(support), accuracy=accuracy,
                                      macro_f1_supported=macro, macro_f1_all_labels=all_macro))
            oa, om, op = result["original"]
            sa, sm, sp = result["stripped"]
            transitions = Counter((r[f"{model}_original"] == r["true_label_id"],
                                   r[f"{model}_stripped"] == r["true_label_id"]) for r in rows)
            paired.append(dict(**base, **common, accuracy_delta_pp=100 * (sa - oa),
                               macro_f1_delta_pp=100 * (sm - om),
                               both_correct=transitions[True, True],
                               original_only=transitions[True, False],
                               stripped_only=transitions[False, True],
                               both_wrong=transitions[False, False]))
            for cls, n in sorted(support.items()):
                p, r, f = op[cls]
                q, s, g = sp[cls]
                language.append(dict(**base, class_id=cls, language=labels[cls], support=n,
                                     modified_samples=modified[cls], original_precision=p,
                                     stripped_precision=q, original_recall=r, stripped_recall=s,
                                     recall_delta_pp=100 * (s-r), original_f1=f,
                                     stripped_f1=g, f1_delta_pp=100 * (g-f)))
    return aggregate, language, paired, unchanged


def verify_external(archive_dir, freeze):
    """Hash frozen binaries and attest notebook source/output without loading models."""
    references = (freeze["transformer"]["approved_reference"]["artifact"],
                  freeze["fasttext"]["artifact"])
    for ref in references:
        path = archive_dir / ref["archive"]
        require(file_digest(path) == ref["archive_sha256"], "Frozen model archive mismatch")
        with ZipFile(path) as model_zip, model_zip.open(ref["member_path"]) as stream:
            require(model_zip.getinfo(ref["member_path"]).file_size == ref["size_bytes"] and
                    hashlib.file_digest(stream, "sha256").hexdigest() == ref["sha256"],
                    "Frozen model member mismatch")
    wheel = archive_dir / "fasttext-0.9.3-cp313-cp313-linux_x86_64.whl"
    require(file_digest(wheel) == freeze["fasttext"]["wheel_sha256"], "External wheel mismatch")
    notebook = archive_dir / "stage-e07.ipynb"
    executed = json.loads(notebook.read_bytes())
    original = json.loads((ROOT/"scripts/kaggle/Stage-E07-Kaggle.ipynb").read_bytes())
    code = [c for c in executed["cells"] if c["cell_type"] == "code"]
    reference = [c for c in original["cells"] if c["cell_type"] == "code"]
    require(len(code) == len(reference) == 5 and all(
        "".join(a["source"]).strip() == "".join(b["source"]).strip()
        for a, b in zip(code, reference, strict=True)), "Notebook code changed")
    preflight = "".join("".join(o.get("text", "")) for o in code[0]["outputs"])
    require(all(sha in preflight for sha in (TRANSFER_SHA, freeze["fasttext"]["wheel_sha256"],
            *[r["sha256"] for r in references],
            "afac7e069450ec7ac2995c7b8203ae9445404a68dbc7a66fedb0f64d3720a12e",
            "bd0d63a9ab19cb15594588d1bb1b43c4b1b39d7f102656a391c259ca862e0753")),
            "Notebook preflight evidence mismatch")
    require(not any(o.get("output_type") == "error" for c in code for o in c.get("outputs", [])),
            "Notebook records an execution error")
    return dict(model_archives_verified=2, model_members_verified=2, wheel_verified=True,
                executed_notebook_sha256=file_digest(notebook), matching_code_cells=5,
                notebook_preflight_hashes_match=True)


def audit(archive, output, external_inputs=None):
    require(file_digest(archive) == ARCHIVE_SHA, "Unexpected source ZIP SHA-256")
    sidecar = archive.with_name(archive.name + ".sha256").read_text(encoding="utf-8").split()
    require(sidecar == [ARCHIVE_SHA, archive.name], "Sidecar mismatch")
    require(not output.exists(), "Use a new aggregate-only output directory")
    with ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and z.testzip() is None, "ZIP CRC/duplicate failure")
        audit_manifest = json.loads(z.read("audit_manifest.json"))
        verify_inventory(audit_manifest["files"], set(names)-{"audit_manifest.json"}, z.read)
        manifests = {}
        for folder in ("run", "preflight"):
            manifest = json.loads(z.read(f"{folder}/run_manifest.json"))
            verify_inventory(manifest["artifacts"],
                             [n.split("/", 1)[1] for n in names
                              if n.startswith(folder+"/") and not n.endswith("/run_manifest.json")],
                             lambda n: z.read(f"{folder}/{n}"))
            manifests[folder] = manifest["provenance"]
        transfer = z.read("transfer_manifest.json")
        require(digest(transfer) == TRANSFER_SHA, "Transfer manifest mismatch")
        inventory = json.loads(transfer)["files"]
        require(len(inventory) == 175, "Transfer count mismatch")
        verify_inventory(inventory, [r["path"] for r in inventory], lambda n: (ROOT/n).read_bytes())
        freeze = json.loads((ROOT/FREEZE).read_bytes())
        for folder, provenance in manifests.items():
            require(provenance["scope"] == "validation" and
                    provenance["official_source_accessed"] is False, "Scope mismatch")
            require(provenance["execution"] == ("inference" if folder == "run" else "cohort_audit"),
                    "Execution mismatch")
            require(provenance["freeze_sha256"] == file_digest(ROOT/FREEZE) and
                    provenance["protocol_sha256"] == file_digest(ROOT/"docs/diacritic_robustness_protocol.md") and
                    provenance["eda_sha256"] == file_digest(ROOT/"results/eda/tables/language_script_distribution.csv"),
                    "Protocol/freeze/EDA mismatch")
            require(provenance["model_identities"] ==
                    {"transformer": freeze["transformer"]["approved_reference"]["artifact"],
                     "fasttext": freeze["fasttext"]["artifact"]}, "Model provenance mismatch")
            for path, sha in provenance["source_sha256"].items():
                require(file_digest(ROOT/path) == sha, f"Source mismatch: {path}")
        require(manifests["run"]["device"] == "cpu" and manifests["run"]["threads"] == 1 and
                manifests["run"]["batch_size"] == 32, "Execution configuration mismatch")
        external = verify_external(external_inputs, freeze) if external_inputs else None
        native = manifests["run"]["native"]
        require(native["fasttext"] == "0.9.3" and all(native[k] == freeze["fasttext"][k]
                for k in ("wheel_sha256", "binding_sha256")), "Native build mismatch")
        for name in ("cohort_summary.json", "cohort_by_language.csv", "cohort_membership.csv"):
            require(z.read("run/"+name) == z.read("preflight/"+name), "Cohort drift")
        require(z.read("run/cohort_by_language.csv") == (COHORT/"cohort_by_language.csv").read_bytes(),
                "Local preflight mismatch")
        summary = json.loads(z.read("run/cohort_summary.json"))
        require(summary == json.loads((COHORT/"cohort_summary.json").read_bytes()),
                "Local cohort summary mismatch")
        local_manifest = json.loads((COHORT/"run_manifest.json").read_bytes())
        member_data = z.read("run/cohort_membership.csv")
        member_sha = digest(member_data)
        require(member_sha == summary["membership_sha256"] ==
                next(r["sha256"] for r in local_manifest["artifacts"]
                     if r["path"] == "cohort_membership.csv"), "Local cohort fingerprint mismatch")
        membership = records(member_data)
        labels = json.loads((ROOT/"results/preprocessing/full/label_encoder.json").read_bytes())["id_to_label"]
        require(len(labels) == len(set(labels)) == 235, "Label mapping mismatch")
        split = [r for r in records((ROOT/"data/splits/train_validation_manifest.csv").read_bytes())
                 if r["partition"] == "validation"]
        require(len(split) == len(membership) == 23276, "Validation count mismatch")
        require(len({r["sample_id"] for r in membership}) == len(membership), "Duplicate sample")
        scripts = {}
        for row in records((ROOT/"results/eda/tables/language_script_distribution.csv").read_bytes()):
            key = (-int(row["letter_frequency"]), row["script"])
            scripts[row["label"]] = min(scripts.get(row["label"], key), key)
        supports, changes = Counter(), Counter()
        for row, source in zip(membership, split, strict=True):
            cls = int(row["true_label_id"])
            require(0 <= cls < 235 and row["sample_id"] == source["sample_id"] and
                    labels[cls] == source["label"], "Validation ID/order/label mismatch")
            require(row["script"] == scripts[labels[cls]][1], "Dominant script mismatch")
            n, o, s = (int(row[k]) for k in ("normalized_length", "original_points", "stripped_points"))
            require(o == min(n, 512) and 0 <= s <= o, "Prefix length mismatch")
            if n <= 512:
                require(row["original_sha256"] == source["normalized_hash"], "Original prefix hash mismatch")
            require(all(re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in
                        ("original_sha256", "stripped_sha256")), "Malformed prefix fingerprint")
            changed = row["original_sha256"] != row["stripped_sha256"]
            require(row["modified"] == str(changed) and (row["script"] == "Latin" or not changed),
                    "Modification flag mismatch")
            supports[cls] += 1
            changes[cls] += changed
        eligible = {c for c in supports if scripts[labels[c]][1] == "Latin" and changes[c] >= 20}
        expected_classes = []
        for cls, label in enumerate(labels):
            script = scripts[label][1]
            reason = ("eligible" if cls in eligible else "non_latin_dominant" if script != "Latin"
                      else "fewer_than_minimum_changed")
            expected_classes.append(dict(class_id=cls, language=label, script=script,
                                         validation_support=supports[cls], modified_prefixes=changes[cls],
                                         eligible=cls in eligible, reason=reason))
        check_table(records(z.read("run/cohort_by_language.csv")), expected_classes, ("class_id",))
        selected = []
        for row in membership:
            flag = int(row["true_label_id"]) in eligible
            require(row["eligible"] == str(flag), "Eligibility flag mismatch")
            if flag:
                selected.append(row)
        require(summary["validation_samples"] == len(membership) and
                summary["validation_classes"] == len(supports) and
                summary["eligible_samples"] == len(selected) and
                summary["eligible_classes"] == len(eligible) and
                summary["modified_samples"] == sum(changes[c] for c in eligible) and
                summary["excluded_samples"] == len(membership)-len(selected) and
                summary["excluded_classes"] == len(labels)-len(eligible) and
                summary["class_status_counts"] == dict(Counter(r["reason"] for r in expected_classes)),
                "Cohort summary counts mismatch")
        predicted = records(z.read("run/paired_predictions.csv"))
        require(len(predicted) == len(selected) == 12056 and len(eligible) == 120 and
                sum(r["modified"] == "True" for r in selected) == 10541, "Approved cohort count mismatch")
        for row, member in zip(predicted, selected, strict=True):
            require(all(row[k] == member[k] for k in
                        ("sample_id", "true_label_id", "modified", "original_points", "stripped_points")),
                    "Paired prediction alignment mismatch")
            require(all(0 <= int(row[f"{m}_{c}"]) < 235 for m in MODELS for c in CONDITIONS),
                    "Prediction outside the frozen labels")
        aggregate, language, paired, unchanged = calculate(predicted, labels)
        for name, rows, keys in (
                ("aggregate_metrics.csv", aggregate, ("scope", "model", "condition")),
                ("per_language_metrics.csv", language, ("scope", "model", "class_id")),
                ("paired_changes.csv", paired, ("scope", "model"))):
            check_table(records(z.read("run/"+name)), rows, keys)
        require(summary["selected_original_truncated"] ==
                sum(int(r["normalized_length"]) > 512 for r in selected) and
                summary["selected_shrunk_prefixes"] ==
                sum(int(r["stripped_points"]) < int(r["original_points"]) for r in selected),
                "Truncation summary mismatch")
        output.mkdir(parents=True)
        for name in PUBLIC:
            (output/name).write_bytes(z.read("run/"+name))
        for source, target in (("run/run_manifest.json", "source_run_manifest.json"),
                               ("preflight/run_manifest.json", "source_preflight_manifest.json"),
                               ("audit_manifest.json", "source_audit_manifest.json"),
                               ("transfer_manifest.json", "source_transfer_manifest.json")):
            (output/target).write_bytes(z.read(source))
        result = dict(archive_sha256=ARCHIVE_SHA, zip_entries=len(names),
                      indexed_audit_files=len(audit_manifest["files"]), transferred_files=len(inventory),
                      validation_samples=len(membership), eligible_classes=len(eligible),
                      eligible_samples=len(selected), modified_samples=10541,
                      cohort_sha256=member_sha, aggregate_rows=len(aggregate),
                      per_language_rows=len(language), paired_rows=len(paired),
                      numerical_absolute_tolerance=1e-12, unchanged_prediction_disagreements=unchanged,
                      external_provenance=external, inference_performed=False, official_test_accessed=False)
        (output/"independent_audit.json").write_bytes((json.dumps(result, indent=2)+"\n").encode("utf-8"))
        files = [dict(path=p.name, size_bytes=p.stat().st_size, sha256=file_digest(p))
                 for p in sorted(output.iterdir())]
        (output/"integrity_manifest.json").write_bytes((json.dumps(dict(schema_version=1, files=files),
                                                                  indent=2)+"\n").encode("utf-8"))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--external-inputs", type=Path, help="Optional directory containing the frozen archives, wheel and executed notebook.")
    args = parser.parse_args()
    audit(args.archive, args.output, args.external_inputs)
