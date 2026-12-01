import os
import re
import shutil
import tempfile
from pathlib import Path

from .storage import file_digest, fingerprint, load_dataset, require_public, write_json
from .training import load_model_metadata

ROOT = Path(__file__).resolve().parents[2]


def stage_code(parent, root=ROOT):
    files = [
        Path("pyproject.toml"),
        Path("azure/score.py"),
        Path("azure/environment/Dockerfile.cpu"),
        Path("azure/environment/Dockerfile.gpu"),
        Path("azure/environment/requirements.txt"),
        *[path.relative_to(root) for path in sorted((root / "src" / "venn_lab").glob("*.py"))],
    ]
    checksums = {str(path): file_digest(root / path) for path in files}
    destination = Path(parent).resolve() / "azure-code" / fingerprint(checksums)[:16]
    if destination.exists():
        existing = {
            str(path.relative_to(destination)): file_digest(path)
            for path in destination.rglob("*")
            if path.is_file()
        }
        if existing != checksums:
            raise ValueError("Cloud code staging was modified; choose a fresh output directory")
    else:
        for path in files:
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / path, target)
    return destination


def workspace_client(args):
    subscription = args.subscription or os.environ.get("AZURE_SUBSCRIPTION_ID")
    group = args.resource_group or os.environ.get("AZURE_RESOURCE_GROUP")
    workspace = args.workspace or os.environ.get("AZUREML_WORKSPACE_NAME")
    if not all((subscription, group, workspace)):
        raise ValueError(
            "Specify subscription, resource group and workspace, or their documented env vars"
        )
    try:
        from azure.ai.ml import MLClient
        from azure.identity import DefaultAzureCredential
    except ImportError as error:
        raise ValueError(
            "Install the optional Azure SDK: python -m pip install -e '.[azure]'"
        ) from error
    return MLClient(DefaultAzureCredential(), subscription, group, workspace)


def require_cloud_consent(args):
    if args.execute and not args.allow_public_cloud:
        raise ValueError(
            "Cloud execution requires --allow-public-cloud; it can incur Azure charges"
        )


def training_job(args):
    manifest, _ = load_dataset(args.data)
    require_public(manifest)
    require_cloud_consent(args)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", args.compute):
        raise ValueError("Use an existing Azure ML compute cluster name")
    code = stage_code(Path(args.output).parent)
    spec = {
        "$schema": "https://azuremlschemas.azureedge.net/latest/commandJob.schema.json",
        "type": "command",
        "display_name": f"venn-cfpb-{args.form}",
        "experiment_name": "venn-lab",
        "code": str(code),
        "compute": f"azureml:{args.compute}",
        "environment": {
            "build": {
                "path": str(code / "azure" / "environment"),
                "dockerfile_path": "Dockerfile.gpu" if args.gpu else "Dockerfile.cpu",
            }
        },
        "inputs": {
            "data": {
                "type": "uri_folder",
                "path": str(Path(args.data).resolve()),
                "mode": "ro_mount",
            }
        },
        "outputs": {
            "model": {"type": "uri_folder", "mode": "rw_mount"},
            "report": {"type": "uri_folder", "mode": "rw_mount"},
        },
        "command": (
            "python -m pip install --no-deps . && "
            "venn-lab embed --data ${{inputs.data}} --output /tmp/venn-embeddings "
            "--cache /tmp/venn-cache.sqlite "
            f"--device {'cuda' if args.gpu else 'cpu'} && "
            "venn-lab train --data ${{inputs.data}} --embeddings /tmp/venn-embeddings "
            f"--form {args.form} --output ${{{{outputs.model}}}}/model && "
            "venn-lab evaluate --data ${{inputs.data}} --embeddings /tmp/venn-embeddings "
            "--model ${{outputs.model}}/model --output ${{outputs.report}}"
        ),
    }
    write_json(args.output, spec)
    if not args.execute:
        return {
            "status": "dry run; no upload, provisioning or cloud calls",
            "job_spec": str(args.output),
            "environment": "gpu" if args.gpu else "cpu",
            "hardware_validation": "Azure execution requires your workspace; not implied by local validation",
        }
    client = workspace_client(args)
    from azure.ai.ml import load_job

    job = load_job(source=str(Path(args.output).resolve()))
    submitted = client.jobs.create_or_update(job)
    return {"job_name": submitted.name, "studio_url": submitted.studio_url}


def rca_training_job(args):
    from .rca_data import load_prepared

    manifest, _, _ = load_prepared(args.data)
    require_cloud_consent(args)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", args.compute):
        raise ValueError("Use an existing Azure ML compute cluster name")
    parent = Path(args.output).resolve().parent
    code = stage_code(parent)
    data = parent / "azure-rca-data" / fingerprint(manifest)[:16]
    allowed = ["manifest.json", *manifest["checksums"]]
    data.mkdir(parents=True, exist_ok=True)
    for name in allowed:
        source, target = Path(args.data) / name, data / name
        if target.exists() and file_digest(target) != file_digest(source):
            raise ValueError("Staged RCA data changed")
        if not target.exists():
            shutil.copy2(source, target)
    if {p.name for p in data.iterdir()} != set(allowed):
        raise ValueError("Unexpected files in RCA cloud staging")
    spec = {
        "$schema": "https://azuremlschemas.azureedge.net/latest/commandJob.schema.json",
        "type": "command",
        "display_name": "rcaeval-venn-trees",
        "experiment_name": "venn-lab-rca",
        "code": str(code),
        "compute": f"azureml:{args.compute}",
        "environment": {
            "build": {
                "path": str(code / "azure" / "environment"),
                "dockerfile_path": "Dockerfile.gpu" if args.gpu else "Dockerfile.cpu",
            }
        },
        "inputs": {"data": {"type": "uri_folder", "path": str(data), "mode": "ro_mount"}},
        "outputs": {"modeling": {"type": "uri_folder", "mode": "rw_mount"}},
        "environment_variables": {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"},
        "command": (
            "python -m pip install --no-deps . && "
            "venn-lab rca-fit --data ${{inputs.data}} --output ${{outputs.modeling}}/models "
            f"--device {'cuda' if args.gpu else 'cpu'} && "
            "venn-lab rca-evaluate --data ${{inputs.data}} "
            "--modeling ${{outputs.modeling}}/models --output ${{outputs.modeling}}/evaluation"
        ),
    }
    write_json(args.output, spec)
    if not args.execute:
        return {
            "status": "dry run; no cloud calls",
            "job_spec": str(args.output),
            "note": "Public prepared evidence only; no raw telemetry or provider keys.",
        }
    from azure.ai.ml import load_job

    submitted = workspace_client(args).jobs.create_or_update(load_job(source=str(args.output)))
    return {"job_name": submitted.name, "studio_url": submitted.studio_url}


def deploy_model(args):
    metadata = load_model_metadata(args.model)
    require_public(metadata)
    require_cloud_consent(args)
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,30}", args.endpoint):
        raise ValueError("Use a new endpoint name with 3..31 lowercase letters/digits/hyphens")
    if not metadata.get("bundled_reader"):
        raise ValueError(
            "Export with --bundle-reader first; endpoints must not depend on Hub downloads"
        )
    code = stage_code(Path(args.output).parent)
    spec = {
        "endpoint": args.endpoint,
        "model": str(Path(args.model).resolve()),
        "instance_type": args.instance_type,
        "instance_count": 1,
        "auth_mode": "key",
        "environment_build": str(code / "azure" / "environment"),
        "code": str(code),
        "scoring_script": "azure/score.py",
        "privacy": metadata["privacy"],
        "note": "New endpoint only; existing endpoints and traffic are never overwritten.",
    }
    write_json(args.output, spec)
    if not args.execute:
        return {
            "status": "dry run; no model upload or endpoint created",
            "deployment_plan": str(args.output),
        }
    client = workspace_client(args)
    from azure.ai.ml.entities import (
        BuildContext,
        CodeConfiguration,
        Environment,
        ManagedOnlineDeployment,
        ManagedOnlineEndpoint,
        Model,
    )
    from azure.core.exceptions import ResourceNotFoundError

    try:
        client.online_endpoints.get(args.endpoint)
    except ResourceNotFoundError:
        pass
    else:
        raise ValueError(
            "Endpoint already exists; choose a fresh name to avoid changing live traffic"
        )
    endpoint = ManagedOnlineEndpoint(name=args.endpoint, auth_mode="key")
    client.online_endpoints.begin_create_or_update(endpoint).result()
    deployment = ManagedOnlineDeployment(
        name="venn",
        endpoint_name=args.endpoint,
        model=Model(path=str(Path(args.model).resolve()), type="custom_model"),
        environment=Environment(
            build=BuildContext(
                path=str(code / "azure" / "environment"), dockerfile_path="Dockerfile.cpu"
            )
        ),
        code_configuration=CodeConfiguration(code=str(code), scoring_script="azure/score.py"),
        instance_type=args.instance_type,
        instance_count=1,
        request_settings={"request_timeout_ms": 180000, "max_concurrent_requests_per_instance": 1},
    )
    client.online_deployments.begin_create_or_update(deployment).result()
    endpoint.traffic = {"venn": 100}
    client.online_endpoints.begin_create_or_update(endpoint).result()
    with tempfile.TemporaryDirectory(prefix="venn-azure-smoke-") as directory:
        request = Path(directory) / "request.json"
        write_json(request, {"texts": ["My credit card has an unexpected annual fee."]})
        response = client.online_endpoints.invoke(
            endpoint_name=args.endpoint, deployment_name="venn", request_file=str(request)
        )
    return {"endpoint": args.endpoint, "status": "deployed and invoked", "smoke_response": response}
