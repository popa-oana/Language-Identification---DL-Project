import pytest

from language_identification.evaluation.comparison import EvaluationRecord
from language_identification.evaluation.diacritic_robustness import (
    build_pairs, prediction_rows, strip_latin_marks, summarize,
)


@pytest.mark.parametrize(('text','expected'),[
    ('Café Știință, mañana, naïve','Cafe Stiinta, manana, naive'),
    ('Cafe\u0301','Cafe'), ('ά اَ क़ 中文 😀','ά اَ क़ 中文 😀'),
    ('\u0301a','\u0301a'), ('łøß','łøß'), ('a\u0301\u0903','a\u0903'),
    ('é\u0301','e'), ('București','Bucuresti'), ('á\u20dd','a\u20dd'),
])
def test_transform(text,expected):
    assert strip_latin_marks(text)==expected


def test_invalid_unicode():
    with pytest.raises(UnicodeError):strip_latin_marks('\ud800')
    with pytest.raises(TypeError):strip_latin_marks(1)


def fixture():
    return [EvaluationRecord('train:1',0,False,'  Café '),EvaluationRecord('train:2',0,False,'plain'),
            EvaluationRecord('train:3',1,False,'ό'),EvaluationRecord('train:4',2,False,'x'*512+'é'),
            EvaluationRecord('train:5',0,False,'a'*511+'é'+'suffix')]


def test_selection_and_prefix():
    labels=['fra','ell','eng'];scripts={'fra':'Latin','ell':'Greek','eng':'Latin'}
    pairs,selected,classes=build_pairs(fixture(),labels,scripts,min_changed=2)
    assert [p.sample_id for p in selected]==['train:1','train:2','train:5']
    assert [c['reason'] for c in classes]==['eligible','non_latin_dominant','fewer_than_minimum_changed']
    assert pairs[3].original.prefix==pairs[3].stripped.prefix=='x'*512
    assert selected[-1].stripped.prefix=='a'*511+'e'
    assert selected[-1].original.normalized_length>512
    assert selected[1].changed is False


def test_no_refill_shrinking_prefix():
    records=[EvaluationRecord('train:1',0,False,'a\u0316'+'x'*510+'Z')]
    _,selected,_=build_pairs(records,['eng'],{'eng':'Latin'},min_changed=1)
    assert len(selected[0].original.prefix)==512 and len(selected[0].stripped.prefix)==511
    assert 'Z' not in selected[0].stripped.prefix


def test_alignment_and_metrics():
    _,selected,_=build_pairs(fixture(),['fra','ell','eng'],{'fra':'Latin','ell':'Greek','eng':'Latin'},min_changed=2)
    pred={'transformer_original':[0,0,0],'transformer_stripped':[1,0,0],
          'fasttext_original':[0,0,1],'fasttext_stripped':[0,0,0]}
    rows=prediction_rows(selected,pred,3); assert [r['sample_id'] for r in rows]==[p.sample_id for p in selected]
    aggregate,language,changes=summarize(rows,['fra','ell','eng'])
    t=next(r for r in changes if r['scope']=='changed_only' and r['model']=='transformer');assert t['accuracy_delta_pp']==-50
    b=next(r for r in aggregate if r['scope']=='eligible' and r['model']=='transformer' and r['condition']=='original');assert b['macro_f1_supported']==1 and b['macro_f1_all_labels']==pytest.approx(1/3)
    assert len(language)==4
    with pytest.raises(ValueError):prediction_rows(selected,{**pred,'transformer_original':[0]},3)
    with pytest.raises(ValueError):summarize(rows+rows,['fra','ell','eng'])


def test_reject_non_development_or_duplicate():
    for records in [[EvaluationRecord('test:1',0,False,'é')],fixture()+[fixture()[0]]]:
        with pytest.raises(ValueError):build_pairs(records,['fra','ell','eng'],{'fra':'Latin','ell':'Greek','eng':'Latin'},min_changed=1)
