"""Reproducible technical E2E verification with synthetic data and mocked ML.

This is a software verification run, never a scientific experiment.
"""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import sys
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image
from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.context.captioning import CaptionResult
from vocabulary_ranking.datasets import ExperimentConfig, WeightSearchConfig
from vocabulary_ranking.evaluation.experiments import _plain
from vocabulary_ranking.evaluation.protocol import FullExperimentProtocol, ProtocolConfig
from vocabulary_ranking.models import DetectedObject


def synthetic_pipeline(config):
    pipeline = config.build_pipeline()
    detector = Mock()
    detector.config = config.detector
    detector.detect.return_value = [DetectedObject("cup", .9, (.2, .2, .8, .8), .36)]
    pipeline.detector = detector
    caption = Mock()
    caption.config = config.context
    caption.generate.return_value = CaptionResult("a red cup", "mock-caption", "synthetic-v1")
    pipeline.context_analyzer.backend = caption
    embeddings = Mock()
    embeddings.config = config.semantic
    embeddings.encode_image.return_value = [1, 0]
    embeddings.encode_text.side_effect = lambda prompts: [[1, 0] for _ in prompts]
    pipeline.scorer.semantic.backend = embeddings
    return pipeline


def verify(output_dir):
    root = Path(output_dir).resolve()
    # Refuse to overwrite evidence from a previous verification run.
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty output directory for this verification run")
    root.mkdir(parents=True, exist_ok=True)
    resources = root / "synthetic"
    resources.mkdir()
    (resources / "cefr.csv").write_text("word,cefr\ncup,A1\nred,A1\n", encoding="utf-8")
    (resources / "frequency.csv").write_text("word,frequency\ncup,100\nred,10\n", encoding="utf-8")
    for name, count, role in (("A", 10, "development_source"), ("B", 3, "external_test")):
        samples = []
        for i in range(count):
            image = resources / f"{name}{i}.png"
            Image.new("RGB", (8, 6), "red").save(image)
            samples.append(dict(sample_id=f"synthetic_{name}_{i}", image=image.name, scene="kitchen",
                                target_level="A1", reference_vocabulary=["cup", "red"], reference_relevance={"cup": 3, "red": 1}))
        payload = {"metadata": dict(dataset_name=f"Synthetic {name}", dataset_version="fixture-v1",
                    dataset_role=role, source="Generated software test; not scientific annotations", number_of_samples=count),
                   "samples": samples}
        (resources / f"dataset_{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    config = ExperimentConfig(resources / "cefr.csv", resources / "frequency.csv")
    # Identifiers explicitly identify mocks, never claim pretrained inference.
    from dataclasses import replace
    config = replace(config, detector=replace(config.detector, model="mock-yolo", device="cpu"),
                     context=replace(config.context, model="mock-caption", revision="synthetic-v1"),
                     semantic=replace(config.semantic, model="mock-clip", revision="synthetic-v1"))
    result = synthetic_pipeline(config).rank_vocabulary(resources / "A0.png", "A1", 5)
    values = [value for row in result.criterion_matrix.rows
              for value in (*row.raw_scores.as_dict().values(), *row.normalized_scores.as_dict().values())]
    values += [w.final_score for w in result.ranked_words]
    if not all(isfinite(v) and 0 <= v <= 1 for v in values):
        raise AssertionError("Nonfinite or unbounded score")
    if list(result.ranked_words) != sorted(result.ranked_words,
            key=lambda w: (-w.final_score, -w.scores.semantic, w.word)):
        raise AssertionError("Ranking order invalid")
    for explanation in result.explain():
        if not isclose(sum(explanation.final["weighted_contributions"].values()), explanation.final["R"], abs_tol=1e-9):
            raise AssertionError("Weighted sum differs from final score")
    protocol = ProtocolConfig(resources / "dataset_A.json", resources / "dataset_B.json",
        resources / "split.json", root / "experiment", (config,), WeightSearchConfig(number_of_trials=2, random_seed=42))
    frozen = FullExperimentProtocol(protocol, pipeline_factory=synthetic_pipeline).run()
    metadata = json.loads((root / "experiment/final/metadata.json").read_text())
    internal_hash = metadata["internal_test"]["configuration_hash"]
    cross_hash = metadata["cross_domain_test"]["configuration_hash"]
    if not internal_hash == cross_hash == frozen.configuration_hash:
        raise AssertionError("Final scenarios use different configurations")
    manifest = json.loads((resources / "split.json").read_text())
    if len(manifest["development"]) != 8 or len(manifest["internal_test"]) != 2 or set(manifest["development"]) & set(manifest["internal_test"]):
        raise AssertionError("80/20 split or disjointness failed")
    payload = {"status": "technically verified on synthetic fixtures", "real_model_inference": False,
               "scientific_experiment_completed": False, "scores_finite_and_bounded": True,
               "ranking_order_verified": True, "weighted_sum_verified": True,
               "internal_configuration_hash": internal_hash, "cross_domain_configuration_hash": cross_hash,
               "method_example": _plain(result), "explanations": _plain(result.explain()),
               "protocol_metadata": metadata}
    (root / "verification.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/verification"))
    args = parser.parse_args(argv)
    payload = verify(args.output_dir)
    print(payload["status"])
    print(f"Evidence: {args.output_dir / 'verification.json'}")
    print(f"Internal/cross-domain configuration hash: {payload['internal_configuration_hash']}")


if __name__ == "__main__":
    main()
