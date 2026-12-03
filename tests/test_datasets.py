from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest

from vocabulary_ranking.datasets import (load_dataset, DatasetMetadata, DatasetRole, DatasetPartition,
    DatasetValidationError, DataLeakageError, ExperimentDataset, ExperimentSample, Split,
    split_dataset_a, prepare_experiment_data, validate_independent_datasets,
    DevelopmentOnlyTuner, WeightOptimizer, fit_normalizer_on_development)
from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
from vocabulary_ranking.models import CEFRLevel, CriterionScores, VocabularyCandidate
from vocabulary_ranking.ranking.normalization import ScoreNormalizer


def dataset(tmp_path,n=20,prefix="a",role="development_source"):
    samples = []
    for i in range(n):
        path = tmp_path/f"{prefix}{i}.png"
        Image.new("RGB",(3,2),(i,0,0)).save(path)
        samples.append(ExperimentSample(f"{prefix}{i}",path,"B1",("cup",),{"cup":3,"dog":0},scene="kitchen" if i<n//2 else "park"))
    return ExperimentDataset(DatasetMetadata(prefix,"1",role,"synthetic tests",n),tuple(samples))


def payload(data):
    metadata = data.metadata
    return {"metadata":{"dataset_name":metadata.dataset_name,"dataset_version":metadata.dataset_version,
        "dataset_role":metadata.dataset_role.value,"source":metadata.source,"number_of_samples":len(data.samples)},
        "samples":[{"sample_id":s.sample_id,"image":s.image.name,"scene":s.scene,
            "target_level":s.target_level.value,"expert_ranking":list(s.expert_ranking),"relevance":dict(s.relevance)} for s in data.samples]}


@pytest.mark.parametrize("extension",["json","jsonl"])
def test_loading_schema_and_relative_images(tmp_path,extension):
    data = dataset(tmp_path,2)
    document = payload(data)
    path = tmp_path/f"dataset.{extension}"
    if extension == "json":
        path.write_text(json.dumps(document))
    else:
        path.write_text("\n".join(json.dumps(row) for row in document["samples"]))
        path.with_suffix(".metadata.json").write_text(json.dumps(document["metadata"]))
    assert load_dataset(path) == data


def test_deterministic_proportions_overlap_and_manifest_reuse(tmp_path):
    data = dataset(tmp_path)
    manifest = tmp_path/"splits/a.json"
    first = split_dataset_a(data,manifest)
    assert len(first.development.samples) == 16 and len(first.internal_test.samples) == 4
    assert not {s.sample_id for s in first.development.samples} & {s.sample_id for s in first.internal_test.samples}
    before = manifest.read_bytes()
    reversed_data = replace(data,samples=tuple(reversed(data.samples)))
    second = split_dataset_a(reversed_data,manifest)
    assert [s.sample_id for s in first.development.samples] == [s.sample_id for s in second.development.samples]
    assert manifest.read_bytes() == before
    third = split_dataset_a(data,tmp_path/"second.json")
    assert third.development.samples == first.development.samples


def test_stratification_and_configurable_seed(tmp_path):
    data = dataset(tmp_path,10)
    split = split_dataset_a(data,tmp_path/"one.json",seed=1)
    assert sum(s.scene=="kitchen" for s in split.internal_test.samples) == 1
    assert sum(s.scene=="park" for s in split.internal_test.samples) == 1
    other = split_dataset_a(data,tmp_path/"two.json",seed=99)
    assert other.internal_test.samples != split.internal_test.samples


def test_unlabeled_singletons_and_small_data(tmp_path):
    data = dataset(tmp_path,2)
    data = replace(data,samples=tuple(replace(s,scene=None,category=f"category-{i}") for i,s in enumerate(data.samples)))
    split = split_dataset_a(data,tmp_path/"small.json")
    assert len(split.development.samples) == len(split.internal_test.samples) == 1


def test_manifest_mismatch_and_tampering(tmp_path):
    data = dataset(tmp_path,10)
    path = tmp_path/"split.json"
    split_dataset_a(data,path)
    with pytest.raises(DatasetValidationError): split_dataset_a(data,path,seed=43)
    with pytest.raises(DatasetValidationError): split_dataset_a(replace(data,metadata=replace(data.metadata,dataset_version="2")),path)
    document = json.loads(path.read_text())
    document["internal_test"][0] = document["development"][0]
    path.write_text(json.dumps(document))
    with pytest.raises(DatasetValidationError): split_dataset_a(data,path)


def test_independent_a_b_and_overlap_ids(tmp_path):
    a,b = dataset(tmp_path,10),dataset(tmp_path,5,"b","external_test")
    experiment = prepare_experiment_data(a,b,tmp_path/"split.json")
    assert experiment.cross_domain_test.split == Split.CROSS_DOMAIN_TEST
    assert len(experiment.cross_domain_test.samples) == 5
    overlap = replace(b,samples=(replace(b.samples[0],sample_id=a.samples[0].sample_id),)+b.samples[1:])
    with pytest.raises(DataLeakageError): validate_independent_datasets(a,overlap)


@pytest.mark.parametrize("change",[
    {"target_level":"B3"}, {"sample_id":""}, {"image":"missing.png"},
    {"expert_ranking":["cup","CUP"]}, {"expert_ranking":["dog"]},
    {"relevance":{"cup":-1}}, {"relevance":{"cup":True}}, {"relevance":{"cup":float("nan")}},
    {"relevance":{"cup":float("inf")}}, {"relevance":{"cup":"3"}},
    {"relevance":{"cup":3,"CUP":3}}, {"expert_ranking":["dog","cup"],"relevance":{"dog":1,"cup":3}},
])
def test_invalid_samples(tmp_path,change):
    document = payload(dataset(tmp_path,2))
    document["samples"][0].update(change)
    path = tmp_path/"invalid.json"
    path.write_text(json.dumps(document))
    with pytest.raises(DatasetValidationError): load_dataset(path)


def test_duplicate_ids_and_bad_metadata(tmp_path):
    document = payload(dataset(tmp_path,2))
    document["samples"][1]["sample_id"] = document["samples"][0]["sample_id"]
    path = tmp_path/"data.json"
    path.write_text(json.dumps(document))
    with pytest.raises(DatasetValidationError): load_dataset(path)
    document["samples"].pop()
    path.write_text(json.dumps(document))
    with pytest.raises(DatasetValidationError): load_dataset(path)


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path/"invalid.json"
    path.write_text('{"metadata":{},"metadata":{},"samples":[]}')
    with pytest.raises(DatasetValidationError): load_dataset(path)


@pytest.mark.parametrize("component",[DevelopmentOnlyTuner,WeightOptimizer])
def test_tuning_guards_all_test_splits(tmp_path,component):
    data = prepare_experiment_data(dataset(tmp_path,10),dataset(tmp_path,4,"b","external_test"),tmp_path/"split.json")
    operation = Mock(return_value=RankingWeights())
    tuner = component(operation)
    for forbidden in (data.dataset_a.internal_test,data.cross_domain_test):
        with pytest.raises(DataLeakageError): tuner.fit(forbidden)
    operation.assert_not_called()
    assert tuner.fit(data.dataset_a.development) == RankingWeights()
    operation.assert_called_once_with(data.dataset_a.development)


def test_external_cannot_masquerade_as_development(tmp_path):
    b = dataset(tmp_path,2,"b","external_test")
    with pytest.raises(DataLeakageError): DatasetPartition(b,Split.DEVELOPMENT,b.samples)


def test_normalization_fit_guard_and_foreign_matrix_ids(tmp_path):
    data = prepare_experiment_data(dataset(tmp_path,10),dataset(tmp_path,4,"b","external_test"),tmp_path/"split.json")
    normalizer = ScoreNormalizer("min-max")
    with pytest.raises(DataLeakageError): fit_normalizer_on_development(normalizer,data.cross_domain_test,{})
    with pytest.raises(DataLeakageError): fit_normalizer_on_development(normalizer,data.dataset_a.internal_test,{})
    with pytest.raises(DataLeakageError): fit_normalizer_on_development(normalizer,data.dataset_a.development,{"foreign":None})
    assert normalizer.fitted_ranges is None
    scores = CriterionScores(0.5,0.5,0.5,0.5,0.5)
    matrix = CriterionMatrix((CandidateEvaluation(VocabularyCandidate("cup"),scores,{},None,{}),),CEFRLevel.B1,Path("image.png"),(),{})
    matrices = {s.sample_id:matrix for s in data.dataset_a.development.samples}
    assert fit_normalizer_on_development(normalizer,data.dataset_a.development,matrices) is normalizer
    assert normalizer.fitted_ranges["visual"].minimum == 0.5
