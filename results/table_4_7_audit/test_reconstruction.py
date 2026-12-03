"""Small synthetic tests; no real image, reference or model access."""
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('table47_replay',Path(__file__).with_name('reconstruct_v2.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def row(visual):
    return dict(visual=visual,semantic=.5,cefr=0,educational=0,context=0)


WEIGHTS=dict(visual=1,semantic=0,cefr=0,educational=0,context=0)


def test_unknown_unjudged_order_does_not_change_metrics():
    scores={'known':row(.95),'sign':row(0),'other':row(.3)}
    values,proof=module.invariant_metrics(list(scores),scores,WEIGHTS,{'known':1},'sign',.1,.8)
    assert proof['conservative_rank_positions_tested']==2
    assert values==module.measure(['known','sign','other'],{'known':1})


def test_rank_variation_affecting_relevant_word_fails_closed():
    scores={'known':row(.5),'sign':row(0),'other':row(.3)}
    with pytest.raises(module.DataLeakageError,match='depend on unknown visual'):
        module.invariant_metrics(list(scores),scores,WEIGHTS,{'known':1},'sign',.1,.8)


def test_empty_positive_reference_obeys_existing_zero_convention():
    scores={'known':row(.5),'sign':row(0),'other':row(.3)}
    values,proof=module.invariant_metrics(list(scores),scores,WEIGHTS,{'known':0},'sign',0,1)
    assert values==(0,0,0,0,0) and proof['conservative_rank_positions_tested']==3


def test_per_sample_f1_full_ranking_ap():
    metrics=module.measure(['wrong','known'],{'known':1})
    assert metrics==(pytest.approx(.2),1,pytest.approx(1/3),pytest.approx(1/1.584962500721156),.5)


def test_tied_block_enumeration_is_conservative():
    scores={'a':row(.5),'b':row(.5),'sign':row(0)}
    _,proof=module.invariant_metrics(list(scores),scores,WEIGHTS,{},'sign',0,1)
    assert proof['conservative_rank_positions_tested']==3
