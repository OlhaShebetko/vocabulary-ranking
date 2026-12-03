"""Verify the standalone technical evidence script without heavy models."""
import json
from pathlib import Path
import subprocess
import sys


def test_verification_script_records_explicit_synthetic_status(tmp_path):
    directory = tmp_path / "verification"
    process = subprocess.run([sys.executable, "scripts/verify_prototype.py", "--output-dir", str(directory)],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    payload = json.loads((directory / "verification.json").read_text())
    assert payload["status"] == "technically verified on synthetic fixtures"
    assert not payload["real_model_inference"]
    assert not payload["scientific_experiment_completed"]
    assert payload["internal_configuration_hash"] == payload["cross_domain_configuration_hash"]
    assert payload["scores_finite_and_bounded"] and payload["ranking_order_verified"] and payload["weighted_sum_verified"]
    assert [w["word"] for w in payload["method_example"]["ranked_words"]] == ["cup", "red"]
    assert (directory / "experiment/final/report.md").exists()
