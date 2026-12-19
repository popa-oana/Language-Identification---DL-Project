"""Synthetic-only tests for E06 validation audit and input batching."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_onnx_e06_validation import padded, batches, write_logits
from audit_onnx_e06_validation import compare_logits, load_logits, timing_summary


def test_natural_padding_and_short_final_batch():
    rows=[{"ids":[2,1,7]},{"ids":[3]},{"ids":[1,4]}]
    parts=list(batches(rows,2))
    assert [len(p) for p in parts]==[2,1]
    ids,mask=padded(parts[0])
    assert ids.tolist()==[[2,1,7],[3,0,0]]
    assert mask.tolist()==[[True,True,True],[True,False,False]]
    assert padded(parts[1])[0].shape==(1,2)


def test_strict_numeric_and_stable_top_five():
    a=np.zeros((2,235),dtype=np.float32)
    b=a.copy();b[0,1]=1
    r=compare_logits(a,b,np.array([0,2]))
    assert r["allclose_rows"]==1 and not r["allclose"]
    assert r["top1_agreement_count"]==1
    assert r["top5_set_agreement_count"]==2
    assert r["reference_only_correct"]==1 and r["both_wrong"]==1
    assert r["max_abs"]==1
    with pytest.raises(ValueError):
        compare_logits(a,b[:1])


def test_logit_file_shape_and_integrity(tmp_path):
    a=np.arange(470,dtype=np.float32).reshape(2,235)
    path=tmp_path/"logits.f32"
    write_logits(path,a)
    assert np.array_equal(load_logits(path,2),a)
    with pytest.raises(ValueError):
        load_logits(path,1)
    with pytest.raises(FileExistsError):
        write_logits(path,a)


def test_timing_counts_and_nearest_rank_p95():
    row={"warmups":2,"passes":5,"samples_per_pass":1000,"batch_size":32,
         "raw_ms":[[1.0]*31+[2.0]]*5}
    out=timing_summary(row)
    assert out["observations"]==160 and out["median_ms"]==1.0 and out["p95_ms"]==1.0
    assert out["throughput_examples_s"]==pytest.approx(5000000/165)
    with pytest.raises(ValueError):
        timing_summary({**row,"passes":4})
