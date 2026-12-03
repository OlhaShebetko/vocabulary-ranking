import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from unittest.mock import Mock

import pytest

from vocabulary_ranking.cli import main, to_json_data
from vocabulary_ranking.config import RankingConfig
from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
from vocabulary_ranking.models import CEFRLevel, CriterionScores, RankedWord, SceneContext, VocabularyCandidate
from vocabulary_ranking.pipeline.result import RankingInputMetadata, RankingResult
from vocabulary_ranking.vision.errors import CorruptedImageError


@pytest.fixture
def setup(tmp_path):
    (tmp_path/"cefr.csv").write_text("word,cefr\ncup,A1\n")
    (tmp_path/"stats.csv").write_text("word,frequency\ncup,1\n")
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"cefr_lexicon":"cefr.csv","lexical_statistics":"stats.csv"}))
    scores = CriterionScores(0.1,0.2,0.3,0.4,0.5)
    candidate = VocabularyCandidate("cup",("object",))
    matrix = CriterionMatrix((CandidateEvaluation(candidate,scores,{},None,{},scores),),CEFRLevel.B1,tmp_path/"image.png",(),{})
    result = RankingResult(RankingInputMetadata(tmp_path/"image.png",8,6,"PNG"),(),SceneContext(),(candidate,),
                          (RankedWord("cup",scores,0.275,1),),matrix,RankingConfig("B1",10),{}, {"semantic":"mock-model"},{"total":0.1})
    pipeline = Mock()
    pipeline.rank_vocabulary.return_value = result
    factory = Mock(return_value=pipeline)
    args = ["--image",str(tmp_path/"image.png"),"--level","B1","--config",str(config)]
    return args, factory, config


def test_table_and_full_json(setup,tmp_path,capsys):
    args,factory,_ = setup
    output = tmp_path/"result.json"
    assert main(args+["--output",str(output)],pipeline_factory=factory) == 0
    text = capsys.readouterr().out
    for heading in ("Rank","Word","Visual","Semantic","CEFR","Educational","Context","Final"):
        assert heading in text
    assert "cup" in text and "0.2750" in text
    data = json.loads(output.read_text())
    assert data["candidate_count"] == 1
    assert data["criterion_matrix"]["rows"][0]["normalized_scores"]["semantic"] == 0.2
    assert data["ranking_config"]["target_level"] == "B1"
    assert data["ranked_words"][0]["scores"]["visual"] == 0.1
    assert data["model_identifiers"]["semantic"] == "mock-model"


def test_device_and_relative_paths(setup):
    args,factory,config = setup
    assert main(args+["--device","cpu","--top-k","1"],pipeline_factory=factory) == 0
    kwargs = factory.call_args.kwargs
    assert kwargs["cefr_lexicon"] == (config.parent/"cefr.csv").resolve()
    for name in ("detector_config","context_config","semantic_config"):
        assert kwargs[name].device == "cpu"
    assert factory.return_value.rank_vocabulary.call_args.args[1:] == ("B1",1)


@pytest.mark.parametrize("options", [["--level","A0"],["--top-k","0"],["--top-k","-1"],["--top-k","abc"]])
def test_invalid_request(setup,options):
    args,factory,_ = setup
    with pytest.raises(SystemExit) as exc:
        main(args+options,pipeline_factory=factory)
    assert exc.value.code == 2
    factory.assert_not_called()


@pytest.mark.parametrize("content", ["not json",'{}','{"unexpected":1}'])
def test_config_error(setup,content,capsys):
    args,factory,config = setup
    config.write_text(content)
    assert main(args,pipeline_factory=factory) == 2
    assert "Configuration error" in capsys.readouterr().err
    factory.assert_not_called()


@pytest.mark.parametrize("error,message", [(CorruptedImageError("bad pixels"),"Invalid image"),
    (FileNotFoundError("missing.pt"),"Model/inference failure"),
    (ImportError("torch"),"Missing ML dependency")])
def test_user_errors(setup,error,message,capsys):
    args,factory,_ = setup
    factory.return_value.rank_vocabulary.side_effect = error
    assert main(args,pipeline_factory=factory) == 2
    assert message in capsys.readouterr().err


def test_invalid_device(setup,capsys):
    args,factory,_ = setup
    assert main(args+["--device","invalid"],pipeline_factory=factory) == 2
    assert "Configuration error" in capsys.readouterr().err
    factory.assert_not_called()


def test_export_error(setup,tmp_path,capsys):
    args,factory,_ = setup
    assert main(args+["--output",str(tmp_path/"missing"/"result.json")],pipeline_factory=factory) == 2
    assert "Cannot export JSON" in capsys.readouterr().err


def test_immutable_mapping_serialization():
    assert to_json_data(MappingProxyType({"fields":("noun",)})) == {"fields":["noun"]}


def test_repository_module_help():
    completed = subprocess.run([sys.executable,"-m","src.cli","--help"],capture_output=True,text=True)
    assert completed.returncode == 0
    assert "--image" in completed.stdout and "--config" in completed.stdout


def test_cli_explain_flag_and_export(setup, tmp_path, capsys):
    args, factory, _ = setup
    output = tmp_path/"explained.json"
    assert main(args+["--explain","--output",str(output)],pipeline_factory=factory) == 0
    text = capsys.readouterr().out
    assert "Explain: cup" in text
    assert "weighted_contributions" in text and "C_vis" in text
    data = json.loads(output.read_text())
    assert data["explanations"][0]["word"] == "cup"
    assert data["explanations"][0]["final"]["R"] == data["ranked_words"][0]["final_score"]


@pytest.mark.parametrize("method", ["visual","semantic","cefr","educational"])
def test_ranking_method_cli(setup, method):
    args,factory,_ = setup
    assert main(args+["--ranking-method",method],pipeline_factory=factory) == 0
    assert factory.return_value.rank_vocabulary.call_args.kwargs == {"ranking_method":method}
