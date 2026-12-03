import csv
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
from vocabulary_ranking.resources import prepare_lexical_resources, ResourceValidationError
from vocabulary_ranking.cefr.provider import LocalCEFRProvider
from vocabulary_ranking.lexical.statistics import LocalLexicalStatisticsProvider


@pytest.fixture
def raw(tmp_path):
    ef = tmp_path / 'ef.tsv'
    ef.write_text('tag\tlevel_freq@c1\tword\tlevel_freq@b2\tlevel_freq@a2\tlevel_freq@a1\tlevel_freq@b1\n'
                  'NN\t0\tCup\t0\t5\t1\t0\n'
                  'NN\t1\tcup\t0\t0\t0\t0\n'
                  'NN\t2\tcar\t0\t0\t0\t0\n'
                  'VB\t0\tdrink\t1\t0\t0\t3\n'
                  'NN\t0\ttable\t0\t0\t0\t0\n'
                  'NN\t1\thot dog\t0\t0\t0\t0\n')
    sf = tmp_path / 'sf.txt'
    sf.write_text('SUBTLWF\tFREQcount\tWord\n10\t500\tCup\n10\t500\tcup\n2\t100\tcar\n3\t150\tcars\n0\t0\tdrink\n5\t250\tthe\n')
    return ef, sf


def entries(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_schema_mapping_duplicates_units_coverage_and_metadata(raw, tmp_path):
    ef, sf = raw
    output = tmp_path / 'prepared'
    stats = prepare_lexical_resources(ef, sf, output_dir=output)
    levels = {r['word']: r['cefr'] for r in entries(output / 'cefr.csv')}
    assert levels == {'cup': 'A1', 'car': 'C1', 'drink': 'B1'}
    frequencies = {r['word']: float(r['frequency']) for r in entries(output / 'lexical_statistics.csv')}
    assert frequencies == {'cup': 10, 'car': 5, 'drink': 0}
    assert stats['rows']['efllex']['duplicates_resolved'] == 1
    assert stats['rows']['subtlex_us']['duplicates_resolved'] == 2
    assert stats['rows']['efllex']['unannotated_rows'] == 1
    assert stats['coverage']['cefr_with_frequency_ratio'] == 1
    metadata = json.loads((output / 'lexical_resources.metadata.json').read_text())
    assert metadata['sources']['efllex']['headers'][0] == 'tag'
    assert metadata['sources']['subtlex_us']['source_sha256']
    assert metadata['preprocessed_at'] and metadata['normalizer_versions']['simplemma']
    assert LocalCEFRProvider(output/'cefr.csv').get_level('car').value == 'C1'
    assert LocalLexicalStatisticsProvider(output/'lexical_statistics.csv').get_statistics('car').frequency == 5
    assert metadata['experiment_target_levels'] == ['A2','B1','B2']
    assert entries(output/'efllex_profiles.csv')[1]['C1'] == '1.0'


@pytest.mark.parametrize('bad', ['NaN', 'inf', '-1', '', 'not-number'])
def test_malformed_numeric_strict_and_skip(raw, tmp_path, bad):
    ef, sf = raw
    with sf.open('a') as f:
        f.write(f'{bad}\t1\ttable\n')
    with pytest.raises(ResourceValidationError):
        prepare_lexical_resources(ef, sf, output_dir=tmp_path/'strict')
    assert not (tmp_path/'strict').exists()
    stats = prepare_lexical_resources(ef, sf, output_dir=tmp_path/'skip', skip_malformed=True)
    assert stats['rows']['subtlex_us']['malformed_rows'] == 1


def test_conflicting_surface_and_wrong_schema(raw, tmp_path):
    ef, sf = raw
    sf.write_text(sf.read_text()+'11\t500\tcup\n')
    with pytest.raises(ResourceValidationError, match='Conflicting'):
        prepare_lexical_resources(ef, sf, output_dir=tmp_path/'out')
    sf.write_text('Word\tFREQcount\ncup\t10\n')
    with pytest.raises(ResourceValidationError, match='SUBTLWF'):
        prepare_lexical_resources(ef, sf, output_dir=tmp_path/'out')


def test_zip_alias_reproducibility_and_cli(raw, tmp_path):
    ef, sf = raw
    archive = tmp_path/'sf.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('resource.txt', sf.read_text().replace('SUBTLWF', 'SUBTL_WF'))
    a,b = tmp_path/'a',tmp_path/'b'
    prepare_lexical_resources(ef, archive, output_dir=a)
    process = subprocess.run([sys.executable,'-m','vocabulary_ranking','prepare-lexical-resources',
                              '--efllex',str(ef),'--subtlex-us',str(archive),'--output-dir',str(b)],capture_output=True,text=True)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)['cefr_entries'] == 3
    for name in ('cefr.csv','lexical_statistics.csv','efllex_profiles.csv'):
        assert (a/name).read_bytes() == (b/name).read_bytes()


def test_experiment_defaults_retain_all_resource_levels():
    from vocabulary_ranking.evaluation.protocol import load_protocol_config
    config = load_protocol_config('configs/experiment.json')
    assert config.target_levels == ('A2', 'B1', 'B2')
