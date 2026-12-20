"""Audit E07 cohorts or run authorized paired validation inference on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from language_identification.evaluation.diacritic_robustness import build_pairs, prediction_rows, summarize, CONDITIONS, MODELS
from language_identification.evaluation.held_out import (FREEZE_PATH, development_records, load_freeze, load_transformer,
    sha256_file, verify_archive, verify_file, verify_native, verify_transformer_archive)
from language_identification.evaluation.reporting import write_csv, write_json
from language_identification.evaluation.text_length import dominant_scripts
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.vocabulary import CharacterVocabulary
from language_identification.models.config import TransformerConfig

SCRIPT_TABLE = ROOT / "results/eda/tables/language_script_distribution.csv"
SCRIPT_HASH = "f2acc221069a38e49bbfcb5e3a778fb4e5bf866e444ca4759e2ad575a345d8a3"
WILI_MD5 = "3dc5bd41587811ad6b0d04ae2f235f84"
WILI_SHA256 = "727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f"


def export(path, rows):
    if not rows:
        raise ValueError(f"Empty table {path}")
    write_csv(path, rows, list(rows[0]))


def training_members(archive, target):
    with archive.open('rb') as f:
        md5 = hashlib.file_digest(f, 'md5').hexdigest()
    if md5 != WILI_MD5 or sha256_file(archive) != WILI_SHA256:
        raise ValueError("WiLI archive fingerprint mismatch.")
    with ZipFile(archive) as z:
        for name in ('x_train.txt', 'y_train.txt'):
            matches = [i for i in z.infolist() if Path(i.filename).name == name and not i.is_dir()]
            if len(matches) != 1:
                raise ValueError(f"Expected a unique training member: {name}")
            with z.open(matches[0]) as src, (target/name).open('xb') as dst:
                shutil.copyfileobj(src, dst)


def fingerprint(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def audit(output, pairs, selected, classes, labels):
    selected_ids = {p.sample_id for p in selected}
    memberships = [dict(sample_id=p.sample_id, true_label_id=p.true_label_id, script=p.script,
                        eligible=p.sample_id in selected_ids, modified=p.changed,
                        normalized_length=p.original.normalized_length, original_points=p.original.effective_length,
                        stripped_points=p.stripped.effective_length, original_sha256=fingerprint(p.original.prefix),
                        stripped_sha256=fingerprint(p.stripped.prefix)) for p in pairs]
    export(output/'cohort_membership.csv', memberships)
    export(output/'cohort_by_language.csv', classes)
    summary = dict(validation_samples=len(pairs), validation_classes=len(labels), eligible_samples=len(selected),
                   eligible_classes=len({p.true_label_id for p in selected}), modified_samples=sum(p.changed for p in selected),
                   excluded_samples=len(pairs)-len(selected), excluded_classes=sum(not c['eligible'] for c in classes),
                   class_status_counts=dict(Counter(c['reason'] for c in classes)),
                   selected_original_truncated=sum(p.original.normalized_length>512 for p in selected),
                   selected_shrunk_prefixes=sum(p.stripped.effective_length<p.original.effective_length for p in selected),
                   membership_sha256=sha256_file(output/'cohort_membership.csv'))
    write_json(output/'cohort_summary.json', summary)
    return summary


def predict(model, ft, pairs, vocab, encoder):
    import torch
    from language_identification.baselines.fasttext import DevelopmentRecord, predict_ids
    from language_identification.data.collation import collate_token_sequences
    predictions = {}
    for condition in CONDITIONS:
        records = [DevelopmentRecord(p.sample_id, p.true_label_id, getattr(p,condition)) for p in pairs]
        result = []
        with torch.inference_mode():
            for start in range(0,len(records),32):
                batch=records[start:start+32]
                ids=[[vocab.get_id(c) for c in r.text.prefix] for r in batch]
                padded=collate_token_sequences(ids,vocab_size=len(vocab),max_length=512)
                logits=model(torch.tensor(padded.input_ids,dtype=torch.long),torch.tensor(padded.attention_mask,dtype=torch.bool))
                if logits.shape!=(len(batch),encoder.num_classes) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid Transformer logits.")
                result.extend(logits.argmax(dim=1).tolist())
        predictions[f'transformer_{condition}']=result
        predictions[f'fasttext_{condition}']=predict_ids(ft,records,encoder,batch_size=32)
        print(f'{condition}: both models predicted {len(records)} examples',flush=True)
    return predictions


def figures(output, aggregate, per_language):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for scope in ('eligible','changed_only'):
        fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
        for ax,metric,title in zip(axes,('accuracy','macro_f1_supported'),('Accuracy','Macro-F1 (supported classes)'),strict=True):
            for x,model in enumerate(MODELS):
                values=[next(r[metric]*100 for r in aggregate if r['scope']==scope and r['model']==model and r['condition']==c) for c in CONDITIONS]
                for j,(v,color) in enumerate(zip(values,('#3377a8','#d08737'),strict=True)):
                    rect=ax.bar(x+(j-.5)*.32,v,width=.30,color=color,label=CONDITIONS[j] if x==0 else None)[0]
                    ax.text(rect.get_x()+rect.get_width()/2,v+1,f'{v:.2f}',ha='center',fontsize=9)
            ax.set(xticks=[0,1],xticklabels=['Transformer','FastText'],ylim=(0,106),ylabel='Percent',title=title);ax.legend(loc='lower left')
        fig.suptitle(f'Diacritic robustness — {scope.replace("_"," ")} validation cohort')
        for ext in ('png','pdf'):fig.savefig(output/f'{scope}_metrics.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
        plt.close(fig)
    rows=[r for r in per_language if r['scope']=='changed_only']
    classes=sorted({r['language'] for r in rows},key=lambda lang: (min(r['f1_delta_pp'] for r in rows if r['language']==lang),lang))[:15]
    fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
    for j,model in enumerate(MODELS):
        vals=[next(r['f1_delta_pp'] for r in rows if r['language']==lang and r['model']==model) for lang in classes]
        ax.barh([i+(j-.5)*.35 for i in range(len(classes))],vals,height=.33,label=model.title(),color=('#3377a8','#d08737')[j])
    ax.set(yticks=range(len(classes)),yticklabels=classes,xlabel='Stripped minus original F1 (percentage points)',title='15 languages with largest observed F1 decreases (changed-only)');ax.axvline(0,color='#444',lw=.8);ax.invert_yaxis();ax.legend()
    for ext in ('png','pdf'):fig.savefig(output/f'language_f1_changes.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wili',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--transformer-archive',type=Path);parser.add_argument('--fasttext-archive',type=Path);parser.add_argument('--wheel',type=Path,required=True)
    parser.add_argument('--training-source',type=Path,help='Private extracted input directory; only x_train/y_train will be read.')
    parser.add_argument('--transformer-checkpoint',type=Path);parser.add_argument('--fasttext-model',type=Path)
    parser.add_argument('--execute-validation',action='store_true');parser.add_argument('--expected-cohort-sha256')
    args=parser.parse_args();output=args.output.resolve()
    if output.exists() or ROOT==output or ROOT in output.parents:parser.error('Use a new private external output directory.')
    if args.execute_validation and not args.expected_cohort_sha256:parser.error('Inference requires the independently audited cohort SHA-256.')
    archive_mode=all((args.wili,args.transformer_archive,args.fasttext_archive))
    direct_mode=all((args.training_source,args.transformer_checkpoint,args.fasttext_model))
    if archive_mode==direct_mode or (archive_mode and any((args.training_source,args.transformer_checkpoint,args.fasttext_model))) or (direct_mode and any((args.wili,args.transformer_archive,args.fasttext_archive))):
        parser.error('Supply exactly one complete private input mode: original archives or their frozen extracted members.')
    freeze=load_freeze(ROOT)
    transformer_ref=freeze['transformer']['approved_reference']['artifact'];fasttext_ref=freeze['fasttext']['artifact']
    if sha256_file(SCRIPT_TABLE)!=SCRIPT_HASH:raise ValueError('EDA script fingerprint mismatch.')
    if archive_mode:
        verify_transformer_archive(args.transformer_archive,freeze);verify_archive(args.fasttext_archive,fasttext_ref)
    else:
        verify_file(args.transformer_checkpoint,transformer_ref['size_bytes'],transformer_ref['sha256'])
        verify_file(args.fasttext_model,fasttext_ref['size_bytes'],fasttext_ref['sha256'])
    if sha256_file(args.wheel)!=freeze['fasttext']['wheel_sha256']:raise ValueError('Patched wheel fingerprint mismatch.')
    native=verify_native(args.wheel,freeze) if args.execute_validation else None
    encoder=LanguageLabelEncoder.load(ROOT/'results/preprocessing/full/label_encoder.json');vocab=CharacterVocabulary.load(ROOT/'results/preprocessing/full/vocabulary.json')
    config=TransformerConfig.load(ROOT/'results/training/experiments/full/transformer_full_tiny_seed42_run001/model_config.json')
    labels=tuple(encoder.get_label(i) for i in range(encoder.num_classes));scripts=dominant_scripts(SCRIPT_TABLE,labels)
    output.mkdir(parents=True)
    provenance=dict(experiment='E07',scope='validation',execution='inference' if args.execute_validation else 'cohort_audit',
                    official_source_accessed=False,input_mode='original_archives' if archive_mode else 'verified_extracted_members',archive_hashes_verified_in_this_run=archive_mode,protocol_sha256=sha256_file(ROOT/'docs/diacritic_robustness_protocol.md'),
                    freeze_sha256=sha256_file(ROOT/FREEZE_PATH),eda_sha256=SCRIPT_HASH,wili_sha256=WILI_SHA256,wili_md5=WILI_MD5,
                    python=sys.version,platform=platform.platform(),unicode=unicodedata.unidata_version,native=native,
                    model_identities={'transformer':freeze['transformer']['approved_reference']['artifact'],'fasttext':freeze['fasttext']['artifact']},
                    source_sha256={p.relative_to(ROOT).as_posix():sha256_file(p) for p in [Path(__file__),ROOT/'src/language_identification/evaluation/diacritic_robustness.py']})
    with tempfile.TemporaryDirectory(prefix='e07-development-') as tmp:
        temp=Path(tmp)
        if archive_mode:
            training_members(args.wili,temp)
        records=development_records(temp if archive_mode else args.training_source,ROOT,encoder)
        pairs,selected,classes=build_pairs(records,labels,scripts);summary=audit(output,pairs,selected,classes,labels)
        print(json.dumps(summary,indent=2),flush=True)
        if args.execute_validation:
            if summary['membership_sha256']!=args.expected_cohort_sha256:raise ValueError('Cohort differs from independent preflight; stop before inference.')
            import torch,fasttext,numpy
            from language_identification.baselines.fasttext import validate_model_labels
            torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
            provenance.update(torch=torch.__version__,numpy=numpy.__version__,device='cpu',threads=1,batch_size=32)
            if archive_mode:
                checkpoint,binary=temp/'transformer.pt',temp/'fasttext.bin'
                verify_archive(args.transformer_archive,transformer_ref,checkpoint)
                verify_archive(args.fasttext_archive,fasttext_ref,binary)
            else:
                checkpoint,binary=args.transformer_checkpoint,args.fasttext_model
            model=load_transformer(checkpoint,freeze,config);ft=fasttext.load_model(str(binary));validate_model_labels(ft,encoder)
            rows=prediction_rows(selected,predict(model,ft,selected,vocab,encoder),len(labels));export(output/'paired_predictions.csv',rows)
            aggregate,language,changes=summarize(rows,labels);export(output/'aggregate_metrics.csv',aggregate);export(output/'per_language_metrics.csv',language);export(output/'paired_changes.csv',changes);figures(output,aggregate,language)
    write_json(output/'run_manifest.json',dict(schema_version=1,provenance=provenance,artifacts=[dict(path=p.name,size_bytes=p.stat().st_size,sha256=sha256_file(p)) for p in sorted(output.iterdir()) if p.is_file()]))


if __name__=='__main__':main()
