import shutil
import subprocess
from pathlib import Path


def test_public_results_are_trackable_but_credentials_weights_and_private_runs_are_not(tmp_path):
    shutil.copyfile(Path(__file__).resolve().parents[1] / ".gitignore", tmp_path / ".gitignore")
    subprocess.run(["git", "-c", "init.templateDir=", "init", "--quiet", str(tmp_path)], check=True)
    included = {
        "data/rcaeval-re2/cases.jsonl",
        "data/rcaeval-re2/answers.jsonl",
        "data/rcaeval-re2/manifest.json",
        "data/rcaeval-re2/source-lock.json",
        "runs/cfpb-linear/evaluation/metrics.json",
        "runs/cfpb-residual/evaluation/report.html",
        "runs/jev-full/results.jsonl",
        "runs/rcaeval/models/modeling.json",
        "runs/rcaeval/models/local-predictions.jsonl",
        "runs/rcaeval/api/requests.jsonl",
        "runs/rcaeval/api/provider-limit.json",
        "runs/rcaeval/start-window-api/results.jsonl",
        "runs/rcaeval/azure-gpt/results.jsonl",
        "runs/rcaeval/azure-gpt/execution.json",
        "runs/rcaeval/azure-decision/requests.jsonl",
        "runs/rcaeval/azure-decision/results.jsonl",
        "runs/rcaeval/azure-decision/execution.json",
        "runs/rcaeval/evaluation-azure/metrics.json",
        "runs/rcaeval/evaluation/metrics.json",
        "runs/rcaeval/evaluation-azure/predictions.jsonl",
    }
    excluded = {
        "key.py",
        "openai_key.py",
        ".env",
        ".venv/bin/python",
        "private/results.jsonl",
        "data/raw/archive.zip",
        "data/private/cases.jsonl",
        "data/rcaeval-re2/extra.json",
        "data/rcaeval-re2/key.py",
        "runs/private/evaluation/metrics.json",
        "runs/unreviewed/results.jsonl",
        "runs/rcaeval/private/results.jsonl",
        "runs/rcaeval/models/trees.joblib",
        "runs/rcaeval/models/venn/families/weights.npz",
        "runs/rcaeval/models/embedding-cache.sqlite",
        "runs/rcaeval/api/key.py",
        "runs/rcaeval/azure-gpt/key.py",
        "runs/rcaeval/azure-decision/key.py",
        "runs/rcaeval/evaluation-azure/extra.json",
        "runs/rcaeval/evaluation/extra.json",
        "runs/rcaeval/azure-code/snapshot/source.py",
        "runs/jev-full/requests.jsonl",
        "artifacts/cfpb-inference/reader/model.safetensors",
    }
    result = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--no-index", "--stdin"],
        cwd=tmp_path,
        input="\n".join(sorted(included | excluded)) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == excluded
