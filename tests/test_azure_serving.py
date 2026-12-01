import argparse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from venn_lab.azure import ROOT, stage_code, training_job
from venn_lab.serving import create_app
from venn_lab.storage import read_json


def job_args(data, output, **kwargs):
    return argparse.Namespace(
        data=data,
        output=output,
        compute="existing-cluster",
        gpu=False,
        form="linear",
        execute=kwargs.get("execute", False),
        allow_public_cloud=False,
    )


def test_azure_private_data_and_unconsented_execution_blocked(tmp_path, prepared, public_data):
    # public_data mutates its fixture manifest, so restore local-only for the first check.
    from venn_lab.storage import write_json

    manifest = read_json(prepared / "manifest.json")
    manifest["privacy"] = "local-only"
    write_json(prepared / "manifest.json", manifest)
    with pytest.raises(ValueError, match="local-only"):
        training_job(job_args(prepared, tmp_path / "job.json"))
    manifest["privacy"] = "public"
    write_json(prepared / "manifest.json", manifest)
    with pytest.raises(ValueError, match="allow-public-cloud"):
        training_job(job_args(prepared, tmp_path / "job.json", execute=True))


def test_staging_contains_only_application_code_not_workspace_data(tmp_path):
    root = tmp_path / "project"
    for relative in (
        "pyproject.toml",
        "azure/score.py",
        "azure/environment/Dockerfile.cpu",
        "azure/environment/Dockerfile.gpu",
        "azure/environment/requirements.txt",
        "src/venn_lab/__init__.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("authored application fixture\n")
    (root / "key.py").write_text("authored credential fixture")
    (root / "unexpected-private.csv").write_text("private fixture")
    destination = stage_code(tmp_path / "output", root=root)
    assert not list(destination.rglob("key.py"))
    assert not list(destination.rglob("*.csv"))
    assert (destination / "src/venn_lab/__init__.py").exists()
    (destination / "unexpected.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="staging was modified"):
        stage_code(tmp_path / "output", root=root)


@pytest.mark.parametrize("gpu", [False, True])
def test_optional_azure_sdk_loads_generated_job(tmp_path, public_data, gpu):
    ml = pytest.importorskip("azure.ai.ml")
    args = job_args(public_data, tmp_path / "job.json")
    args.gpu = gpu
    training_job(args)
    job = ml.load_job(source=str(args.output))
    spec = read_json(args.output)
    assert Path(spec["code"]) != ROOT
    assert spec["inputs"]["data"]["mode"] == "ro_mount"
    assert "venn-lab train" in job.command
    assert spec["environment"]["build"]["dockerfile_path"] == (
        "Dockerfile.gpu" if gpu else "Dockerfile.cpu"
    )


def test_http_contract_without_loading_or_downloading_models():
    class FixturePredictor:
        metadata = {"form": "linear"}

        def predict(self, texts):
            if not all(text.strip() for text in texts):
                raise ValueError("Text cannot be blank")
            return {"predictions": [{"prediction": "fixture"} for _ in texts]}

    client = TestClient(create_app(None, predictor=FixturePredictor()))
    assert client.get("/health").json()["status"] == "ready"
    assert client.post("/predict", json={"texts": ["example"]}).status_code == 200
    assert client.post("/predict", json={"texts": []}).status_code == 422
    assert client.post("/predict", json={"texts": [" "]}).status_code == 422
    assert client.post("/predict", json={"texts": ["example"], "unknown": True}).status_code == 422
