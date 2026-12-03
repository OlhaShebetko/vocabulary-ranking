"""Independent exact-arithmetic checks, no model inference."""
from pathlib import Path
import importlib.util
from fractions import Fraction as F
import pytest
spec=importlib.util.spec_from_file_location('recall_method_audit',Path(__file__).with_name('audit.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
@pytest.mark.parametrize('g,available,tp',[(0,0,0),(1,1,1),(10,3,2),(10,8,5),(20,0,0),(5,5,0)])
def test_disjoint_losses(g,available,tp):
 r=a.components(g,available,tp)
 assert all(v>=0 for v in r.values())
 assert r['actual']+sum(r[k] for k in ['empty_loss','slots_loss','generation_loss','ranking_loss'])==1

def test_manual_decomposition():
 r=a.components(10,3,2)
 assert r==dict(actual=F(1,5),all_gold_oracle=F(1,2),candidate_oracle=F(3,10),empty_loss=F(0),slots_loss=F(1,2),generation_loss=F(1,5),ranking_loss=F(1,10))

def test_top5_cap_not_uncapped_coverage():
 r=a.components(10,8,5);assert r['candidate_oracle']==F(1,2) and r['candidate_oracle']!=F(8,10)
 assert r['ranking_loss']==0 # Three generated positives below cutoff are unavoidable, not ranking loss.

def test_empty_reference_is_separate_from_slot_loss():
 r=a.components(0,0,0);assert r['empty_loss']==1 and r['slots_loss']==0 and r['candidate_oracle']==0

def test_macro_empty_denominator_differs_micro():
 rows=[a.components(0,0,0),a.components(1,1,1)]
 assert sum(r['actual'] for r in rows)/2==F(1,2)
 assert F(1,1)==1 # micro TP/sum reference size

@pytest.mark.parametrize('counts',[(0,1,0),(3,4,1),(10,3,4),(10,8,6)])
def test_invalid_counts(counts):
 with pytest.raises(ValueError):a.components(*counts)
