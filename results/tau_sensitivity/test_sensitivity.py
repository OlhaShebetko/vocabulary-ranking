import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('tau_audit',Path(__file__).with_name('run.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
WEIGHTS={'confidence':.5,'area':.25,'count':.15,'position':.1}
def test_manual_count_change():
    parts={'confidence':.8,'area':.4,'count':1/3,'position':.5}
    assert mod.changed_visual(parts,1,2,WEIGHTS)==pytest.approx(.6)
    assert mod.changed_visual(parts,1,.5,WEIGHTS)==pytest.approx(.65)
def test_no_match_stays_zero():
    for tau in mod.TAUS:assert mod.changed_visual(dict.fromkeys(WEIGHTS,0),0,tau,WEIGHTS)==0
def test_bounded_decreasing_and_no_mutation():
    parts=dict.fromkeys(WEIGHTS,1);original=dict(parts)
    scores=[mod.changed_visual(parts,3,t,WEIGHTS) for t in mod.TAUS]
    assert scores==sorted(scores,reverse=True)
    assert all(0<=s<=1 for s in scores) and parts==original
@pytest.mark.parametrize('tau',[0,-1,float('nan'),float('inf')])
def test_invalid_tau(tau):
    with pytest.raises(ValueError):mod.changed_visual(dict.fromkeys(WEIGHTS,0),0,tau,WEIGHTS)
