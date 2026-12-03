"""Portable inference configuration/CLI guards; no real models or datasets."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from vocabulary_ranking.v2 import portable

CONFIG = Path(__file__).resolve().parents[1] / 'configs/proposed_v2.portable.json'


def test_exact_final_parameters():
    config = json.loads(CONFIG.read_text())
    assert portable.parameter_digest(config) == portable.PARAMETERS_SHA256
    assert config['base']['weights'] == dict(visual=0.1812244759472397,
        semantic=0.1272227096219571, cefr=0.6915528144308032, educational=0., context=0.)
    assert config['base']['visual']['count_scale'] == 2.
    assert config['candidate_generation_version'] == 'v1'
    assert config['base']['normalization_strategy'] == 'identity'


def test_relative_paths_and_explicit_locations(monkeypatch, tmp_path):
    config = json.loads(CONFIG.read_text())
    path = tmp_path / 'configs/final.json';path.parent.mkdir();path.write_text(json.dumps(config))
    hashes = config['lexical_sha256']
    monkeypatch.setattr(portable, 'file_hash', lambda p: hashes['cefr_lexicon' if p.name == 'cefr.csv' else 'lexical_statistics'])
    loaded = portable.load_config(path)
    assert loaded['base']['cefr_lexicon'] == str(tmp_path / 'data/cefr.csv')
    assert loaded['context_parameters']['wordnet_directory'] == str(tmp_path / '.cache/v2-nlp')
    loaded = portable.load_config(path, resource_dir=tmp_path/'lex', cache_dir=tmp_path/'models',
                                  nlp_dir=tmp_path/'nlp', device='auto')
    assert loaded['base']['cefr_lexicon'] == str(tmp_path/'lex/cefr.csv')
    assert loaded['base']['semantic']['cache_dir'] == str(tmp_path/'models')
    assert loaded['base']['semantic']['device'] == 'auto'


@pytest.mark.parametrize('field', ['weights', 'tau', 'candidate', 'revision'])
def test_reject_scientific_drift(tmp_path, field):
    config = json.loads(CONFIG.read_text())
    if field == 'weights': config['base']['weights']['visual'] += .01
    if field == 'tau': config['base']['visual']['count_scale'] = .2
    if field == 'candidate': config['candidate_generation_version'] = 'v2'
    if field == 'revision': config['base']['semantic']['revision'] = 'main'
    path=tmp_path/'bad.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='scientific parameters'):
        portable.load_config(path)


def test_resource_drift_rejected(monkeypatch):
    monkeypatch.setattr(portable, 'file_hash', lambda p:'wrong')
    with pytest.raises(ValueError,match='checksum mismatch'): portable.load_config(CONFIG)


def test_fresh_state_is_not_shared():
    a=portable._FreshImageState();a.write('image','objects',['test'])
    assert a.read('image','objects') == ['test']
    assert portable._FreshImageState().read('image','objects') is None


def test_native_subcommand_dispatch(monkeypatch,tmp_path,capsys):
    from vocabulary_ranking.__main__ import main
    monkeypatch.setattr(portable,'load_config',lambda *a,**k:{'test':True})
    def run(image,config,*,levels):
        assert image == 'test.jpg' and levels == ('B1',)
        return {'results':{'B1':{'top5':[]}}, 'historical_seal_reproduced':False}
    monkeypatch.setattr(portable,'rank_image',run)
    out=tmp_path/'result.json'
    assert main(['proposed-v2','--image','test.jpg','--level','B1','--output',str(out)]) == 0
    assert json.loads(out.read_text())['historical_seal_reproduced'] is False
