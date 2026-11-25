import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


DEMO = Path(__file__).resolve().parents[1] / "ML_Model_Demo"
LEGACY_PYTHON = DEMO / ".venv" / "legacy" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def test_demo_runs_review_and_product_artifacts_outside_the_project(tmp_path):
    assert (DEMO / "run_demo.py").is_file(), "The standalone demo launcher is missing"
    copied = tmp_path / "Submission Demo"
    shutil.copytree(DEMO, copied, ignore=shutil.ignore_patterns(".venv", "__pycache__"))

    result = subprocess.run(
        [sys.executable, "-I", "-W", "error", str(copied / "run_demo.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "Review Trust Detector" in result.stdout
    assert len(re.findall(r"Suspicious text score: (\d+\.\d+)%", result.stdout)) == 2
    assert "Product Manipulation Detector" in result.stdout
    assert re.search(r"Research risk score: (\d+\.\d+)%", result.stdout)


@pytest.mark.skipif(not LEGACY_PYTHON.is_file(), reason="Run demo setup to install the matching legacy environment")
def test_legacy_demo_predicts_buy_and_not_buy_outside_the_project(tmp_path):
    assert (DEMO / "run_demo.py").is_file(), "The standalone demo launcher is missing"
    copied = tmp_path / "Submission Demo"
    shutil.copytree(DEMO, copied, ignore=shutil.ignore_patterns(".venv", "__pycache__"))

    result = subprocess.run(
        [str(LEGACY_PYTHON), "-I", "-W", "error", str(copied / "run_demo.py"), "--model", "buy"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "Legacy Buy Recommendation" in result.stdout
    assert "Prediction: BUY" in result.stdout
    assert "Prediction: NOT BUY" in result.stdout


def test_demo_names_missing_artifact_without_a_traceback(tmp_path):
    launcher = DEMO / "run_demo.py"
    assert launcher.is_file(), "The standalone demo launcher is missing"
    shutil.copy2(launcher, tmp_path)

    result = subprocess.run(
        [sys.executable, "-I", str(tmp_path / launcher.name), "--model", "buy"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )

    assert result.returncode != 0
    assert "buy_recommendation.pkl" in result.stderr
    assert "Traceback" not in result.stderr
