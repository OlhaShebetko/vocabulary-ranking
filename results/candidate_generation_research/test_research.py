from pathlib import Path
import sys,csv,json
import pytest
sys.path.insert(0,str(Path(__file__).parent))
from generator import select_indices

def score(s):return [0,s,.5,.5,0]
def test_preserve_base_no_reference_argument():
 assert select_indices(['base'],['base','extra'],[score(.6),score(.7)],[['object'],['caption_noun']],{'extra'},{'extra'},2,.02)==[0,1]
def test_exclude_ungrounded_dictionary_and_expansion_only():
 assert select_indices(['base'],['base','extra'],[score(.6),score(.9)],[[],['lexical_expansion']],{'extra'},{'extra'},2,.1)==[0]
def test_semantic_margin_and_cap():
 assert select_indices(['b'],['b','z','a','weak'],[score(.6),score(.61),score(.61),score(.4)],[[],['detector'],['caption_noun'],['caption_verb']],{'z','a','weak'},{'z','a','weak'},1,.02)==[0,2]
def test_resource_gates_only_extras():
 assert select_indices(['unknown'],['unknown','extra'],[score(.6),score(.7)],[[],['caption_noun']],set(),{'extra'},3,.1)==[0]
def test_wrong_pool_rejected():
 with pytest.raises(ValueError):select_indices(['missing'],['word'],[score(.5)],[[]],set(),set(),2,.02)
def test_isolated_frozen_configuration():
 p=Path(__file__).parent;d=json.loads((p/'selected_frozen.json').read_text());assert d['selection_partition'].startswith('original Dataset A development') and not d['test_results_used_for_selection'];assert d['weights']['educational']==d['weights']['context']==0

def test_counts_and_level_sums():
 rows=list(csv.DictReader((Path(__file__).parent/'original_v2_confusion_counts.csv').open()))
 assert [int(rows[0][c]) for c in ['tp','fp','fn','tn_conditional']]==[8662,18002,35030,5634]
 for c in ['tp','fp','fn','tn_conditional']:assert int(rows[0][c])==sum(int(r[c]) for r in rows[1:])

def test_development_scope():
 rows=list(csv.DictReader((Path(__file__).parent/'development_comparison.csv').open()));assert len(rows)==12
 for r in rows:assert int(r['n_images'])=={'fit':3200,'validation':800,'all_development':4000}[r['partition']]

def test_control_scope_and_small_effects():
 p=Path(__file__).parent;rows=list(csv.DictReader((p/'control60/summary.csv').open()));assert len(rows)==2
 assert all(int(r['n_images'])==60 and int(r['n_records'])==180 for r in rows)
 assert float(rows[0]['recall'])==float(rows[1]['recall'])
 assert float(rows[1]['ndcg'])<float(rows[0]['ndcg'])
 assert float(rows[1]['n_candidates'])>=float(rows[0]['n_candidates'])

def test_true_vector_svg_and_print_resolution():
 from PIL import Image
 p=Path(__file__).parent
 for level in ['all','A2','B1','B2']:
  assert '<image' not in (p/f'confusion_{level}.svg').read_text()
  with Image.open(p/f'confusion_{level}.png') as im:assert abs(im.info['dpi'][0]-300)<1
