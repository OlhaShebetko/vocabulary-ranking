"""Small local searches on synthetic matrices; no ML inference."""
from dataclasses import replace, FrozenInstanceError
import json
import random
from unittest.mock import Mock

import pytest
from test_experiments import data
from test_pipeline_integration import pipeline
from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
from vocabulary_ranking.datasets import (DataLeakageError, DatasetPartition, WeightOptimizer,
    WeightSearchConfig, fit_normalizer_on_development)
from vocabulary_ranking.evaluation import FrozenConfigurationError, ExperimentRunner
from vocabulary_ranking.models import VocabularyCandidate, CriterionScores
from vocabulary_ranking.ranking.normalization import ScoreNormalizer
from vocabulary_ranking.ranking.ranker import WeightedSumRanker
from vocabulary_ranking.evaluation.metrics import ndcg_at_k


@pytest.fixture
def matrices(data):
    def row(word, scores):
        return CandidateEvaluation(VocabularyCandidate(word, ("object",)), scores, {}, None, {}, scores)
    return {sample.sample_id: CriterionMatrix(
        (row("cup", CriterionScores(1, 0, 0, 0, 0)),
         row("red", CriterionScores(0, 1, 1, 1, 1))),
        sample.target_level, sample.image, (), {}, normalization_parameters={"strategy": "identity"})
        for sample in data.dataset_a.development.samples}


@pytest.mark.parametrize("strategy", ["dirichlet", "random_simplex"])
def test_seeded_search_simplex_and_outputs(data, matrices, tmp_path, strategy):
    config = WeightSearchConfig(search_strategy=strategy, number_of_trials=6, random_seed=12, k=1)
    optimizer = WeightOptimizer(config=config, output_dir=tmp_path / "one")
    global_state = random.getstate()
    result = optimizer.fit(data.dataset_a.development, matrices)
    assert random.getstate() == global_state
    repeated = WeightOptimizer(config=config, output_dir=tmp_path / "two").optimize(data.dataset_a.development, matrices)
    assert result == repeated
    assert len(result.trials) == 8
    assert result.trials[0].kind == "equal"
    assert result.trials[0].weights == RankingWeights(.2, .2, .2, .2, .2)
    assert result.trials[1].kind == "initial"
    assert result.trials[1].weights == RankingWeights()
    for trial in result.trials:
        assert sum(trial.weights.as_dict().values()) == pytest.approx(1)
        assert all(value >= 0 for value in trial.weights.as_dict().values())
        sample = data.dataset_a.development.samples[0]
        expected = ndcg_at_k([w.word for w in WeightedSumRanker(trial.weights).rank_matrix(matrices[sample.sample_id])], sample.relevance, 1)
        assert trial.development_score == expected
    assert result.best_development_score == max(t.development_score for t in result.trials)
    best = json.loads((tmp_path / "one" / "best_weights.json").read_text())
    assert best["weights"] == result.best_weights.as_dict()
    assert best["optimization_metric"] == "NDCG@1"
    assert best["split"] == "development"
    assert best["search_strategy"] == strategy
    assert (tmp_path / "one" / "weight_search.csv").read_bytes() == (tmp_path / "two" / "weight_search.csv").read_bytes()


def test_expert_weights_can_win_and_result_is_immutable(data, matrices, tmp_path):
    result = WeightOptimizer(config=WeightSearchConfig(number_of_trials=2, k=1),
        initial_weights=RankingWeights(1, 0, 0, 0, 0), output_dir=tmp_path).fit(data.dataset_a.development, matrices)
    assert result.best_weights == RankingWeights(1, 0, 0, 0, 0)
    assert result.best_development_score == 1
    with pytest.raises(FrozenInstanceError):
        result.best_weights.visual = .5


@pytest.mark.parametrize("entry", ["fit", "optimize"])
def test_rejects_test_splits_before_matrix_callback_or_io(data, tmp_path, entry):
    builder = Mock()
    optimizer = WeightOptimizer(config=WeightSearchConfig(number_of_trials=1), output_dir=tmp_path / "out")
    for partition in (data.dataset_a.internal_test, data.cross_domain_test, data.cross_domain_test.dataset):
        with pytest.raises(DataLeakageError):
            getattr(optimizer, entry)(partition, fold_matrix_builder=builder)
    builder.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_foreign_ids_and_mismatched_matrix_rejected(data, matrices, tmp_path):
    optimizer = WeightOptimizer(config=WeightSearchConfig(number_of_trials=1), output_dir=tmp_path)
    with pytest.raises(DataLeakageError):
        optimizer.fit(data.dataset_a.development, {"foreign": next(iter(matrices.values()))})
    key = next(iter(matrices))
    matrices[key] = replace(matrices[key], image_source=data.cross_domain_test.samples[0].image)
    with pytest.raises(DataLeakageError):
        optimizer.fit(data.dataset_a.development, matrices)


def test_cross_validation_entirely_inside_development(data, matrices, tmp_path):
    seen = []
    def builder(training, validation):
        train = {s.sample_id for s in training.samples}
        valid = {s.sample_id for s in validation.samples}
        assert not train & valid
        assert train | valid == set(matrices)
        assert training.split.value == validation.split.value == "development"
        seen.append(valid)
        normalizer = ScoreNormalizer("min-max")
        fit_normalizer_on_development(normalizer, training, {key: matrices[key] for key in train})
        return {key: normalizer.transform(matrices[key]) for key in valid}
    config = WeightSearchConfig(number_of_trials=2, cv_folds=3)
    result = WeightOptimizer(config=config, output_dir=tmp_path).fit(
        data.dataset_a.development, fold_matrix_builder=builder)
    assert len(seen) == 3
    assert set.union(*seen) == set(matrices)
    assert all(len(trial.fold_scores) == 3 for trial in result.trials)


def test_prefitted_minmax_cannot_leak_across_cv_folds(data, matrices, tmp_path):
    matrices = {key: replace(matrix, normalization_parameters={"strategy": "min-max"}) for key, matrix in matrices.items()}
    with pytest.raises(DataLeakageError, match="training fold"):
        WeightOptimizer(config=WeightSearchConfig(number_of_trials=1, cv_folds=2), output_dir=tmp_path).fit(data.dataset_a.development, matrices)


def test_result_freeze_and_final_evaluation_guard(pipeline, data, matrices, tmp_path):
    result = WeightOptimizer(config=WeightSearchConfig(number_of_trials=1), output_dir=tmp_path / "tuning").fit(data.dataset_a.development, matrices)
    pipeline.weights = result.best_weights
    frozen = result.freeze(pipeline, data.dataset_a.development)
    assert frozen.configuration["pipeline"]["weights"] == result.best_weights.as_dict()
    with pytest.raises(DataLeakageError):
        result.freeze(pipeline, data.dataset_a.internal_test)
    runner = ExperimentRunner(pipeline, frozen, output_dir=tmp_path / "results")
    pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
    with pytest.raises(FrozenConfigurationError):
        runner.run_cross_domain_test(data.cross_domain_test)


@pytest.mark.parametrize("kwargs", [{"number_of_trials": 0}, {"random_seed": True}, {"k": 0},
    {"cv_folds": 0}, {"search_strategy": "unknown"}, {"dirichlet_alpha": float("nan")}])
def test_invalid_search_config(kwargs):
    with pytest.raises(ValueError):
        WeightSearchConfig(**kwargs)


def test_empty_development_and_too_many_folds(data, matrices, tmp_path):
    development = data.dataset_a.development
    empty = DatasetPartition(development.dataset, "development", ())
    with pytest.raises(ValueError, match="empty"):
        WeightOptimizer(output_dir=tmp_path).fit(empty, {})
    with pytest.raises(ValueError, match="sample count"):
        WeightOptimizer(config=WeightSearchConfig(cv_folds=99), output_dir=tmp_path).fit(development, matrices)
