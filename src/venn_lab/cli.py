import argparse
import json
import sys
from pathlib import Path

from .storage import read_json


def parser():
    root = argparse.ArgumentParser(
        description="Local-first Venn training and public-data comparisons"
    )
    sub = root.add_subparsers(dest="command", required=True)
    workflow = sub.add_parser("rca-run", help="Run one RCA stage using a JSON configuration")
    workflow.add_argument("stage", choices=["prepare", "fit", "plan", "api", "report", "azure-job"])
    workflow.add_argument("--config", type=Path, default=Path("configs/rcaeval-run.json"))
    workflow.add_argument("--execute", action="store_true")
    workflow.add_argument("--allow-public-api", action="store_true")
    workflow.add_argument("--allow-public-cloud", action="store_true")
    sub.add_parser("download-models", help="Download the pinned reader and generic head")
    models = sub.add_parser(
        "jev-models", help="List available Jev models; authenticated GET, no decisions"
    )
    models.add_argument("--key-file", type=Path)
    cfpb = sub.add_parser(
        "cfpb", help="Download the official narrative archive and prepare the demo"
    )
    cfpb.add_argument("--config", type=Path, default=Path("configs/cfpb.json"))
    cfpb.add_argument("--archive", type=Path, default=Path("data/raw/cfpb-nov-dec-2024.zip"))
    cfpb.add_argument("--output", type=Path, required=True)
    cfpb.add_argument("--train-per-class", type=int, default=200)
    cfpb.add_argument("--calibration-per-class", type=int, default=50)
    cfpb.add_argument("--test-per-class", type=int, default=100)
    prepare = sub.add_parser("prepare", help="Import a private CSV/JSONL; always local-only")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--task", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    embed = sub.add_parser("embed")
    embed.add_argument("--data", type=Path, required=True)
    embed.add_argument("--output", type=Path, required=True)
    embed.add_argument("--cache", type=Path, default=Path("artifacts/embedding-cache.sqlite"))
    embed.add_argument("--batch-size", type=int, default=8)
    embed.add_argument("--threads", type=int, default=4)
    embed.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    embed.add_argument("--offline", action="store_true")
    train = sub.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--embeddings", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--form", choices=["linear", "residual"], default="linear")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--max-epochs", type=int, default=24)
    train.add_argument("--offline", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--embeddings", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--neighbors", type=int, default=3)
    evaluate.add_argument("--jev", type=Path)
    evaluate.add_argument("--fresh-device", choices=["cpu", "cuda"])
    evaluate.add_argument("--fresh-limit", type=int, default=20)
    jev = sub.add_parser("jev", help="Plan public-data calls; no network unless --execute")
    jev.add_argument("--data", type=Path, required=True)
    jev.add_argument("--embeddings", type=Path, required=True)
    jev.add_argument("--output", type=Path, required=True)
    jev.add_argument("--model", required=True)
    jev.add_argument("--mode", choices=["both", "zero-shot", "retrieval"], default="both")
    jev.add_argument("--limit", type=int, default=20, help="Preselected test cases, not calls")
    jev.add_argument("--neighbors", type=int, default=3)
    jev.add_argument("--execute", action="store_true")
    jev.add_argument("--allow-public-api", action="store_true")
    jev.add_argument("--max-requests", type=int, default=0, help="Total calls across resumptions")
    jev.add_argument(
        "--key-file", type=Path, help="Raw key or constant API_KEY assignment; never executed"
    )
    export = sub.add_parser(
        "export", help="Export inference-only files; never include training rows"
    )
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--bundle-reader", action="store_true")
    export.add_argument("--allow-download", action="store_true")
    rca_prepare = sub.add_parser("rca-prepare", help="Download pinned public RCAEval RE2 evidence")
    rca_prepare.add_argument("--config", type=Path, default=Path("configs/rcaeval.json"))
    rca_prepare.add_argument("--output", type=Path, required=True)
    rca_fit = sub.add_parser("rca-fit", help="Fit Venn and trees; fresh-input test timings")
    rca_fit.add_argument("--data", type=Path, required=True)
    rca_fit.add_argument("--output", type=Path, required=True)
    rca_fit.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    rca_fit.add_argument("--offline", action="store_true")
    rca_api = sub.add_parser(
        "rca-api", help="Plan GPT/Jev/Decision calls; dry-run unless --execute"
    )
    rca_api.add_argument("--data", type=Path, required=True)
    rca_api.add_argument("--output", type=Path, required=True)
    rca_api.add_argument("--execute", action="store_true")
    rca_api.add_argument("--allow-public-api", action="store_true")
    rca_api.add_argument("--max-requests", type=int, default=0)
    rca_api.add_argument("--openai-key-file", type=Path)
    rca_api.add_argument("--jev-key-file", type=Path)
    rca_api.add_argument("--providers", choices=["both", "gpt", "jev", "decision"], default="both")
    rca_api.add_argument("--azure-endpoint", help="Azure resource URL; Microsoft Entra, no API key")
    rca_api.add_argument("--gpt-model", help="OpenAI model ID, or Azure deployment name")
    rca_api.add_argument("--decision-model", help="Azure native Decision deployment name")
    rca_api.add_argument(
        "--reasoning-effort", choices=["omit", "none", "low", "medium", "high", "xhigh", "max"]
    )
    rca_api.add_argument("--max-output-tokens", type=int)
    rca_api.add_argument(
        "--retry-rate-limits",
        action="store_true",
        help="Explicitly retry HTTP 429 as new counted attempts; never uncertain calls",
    )
    rca_api.add_argument(
        "--min-openai-interval",
        type=float,
        default=10.0,
        help="Minimum seconds between OpenAI sends; pacing excluded from response latency",
    )
    rca_eval = sub.add_parser("rca-evaluate", help="Score component/fault/joint accuracy")
    rca_eval.add_argument("--data", type=Path, required=True)
    rca_eval.add_argument("--modeling", type=Path, required=True)
    rca_eval.add_argument("--api", type=Path)
    rca_eval.add_argument(
        "--gpt-api", type=Path, help="Use a separate GPT run (e.g. Azure), never mix model cohorts"
    )
    rca_eval.add_argument("--decision-api", type=Path, help="Separate Azure Decision run")
    rca_eval.add_argument("--output", type=Path, required=True)
    for name in ("predict", "serve"):
        command = sub.add_parser(name)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        command.add_argument("--allow-download", action="store_true")
        if name == "predict":
            command.add_argument("--input", type=Path, required=True, help='JSON: {"texts": [...]}')
        else:
            command.add_argument("--host", default="127.0.0.1")
            command.add_argument("--port", type=int, default=8000)
    azure = sub.add_parser("azure-job", help="Render optional Azure ML job; no cloud by default")
    azure.add_argument("--data", type=Path, required=True)
    azure.add_argument("--compute", required=True, help="Existing Azure ML compute cluster")
    azure.add_argument("--output", type=Path, required=True)
    azure.add_argument("--form", choices=["linear", "residual"], default="linear")
    azure.add_argument("--gpu", action="store_true")
    deploy = sub.add_parser("azure-deploy", help="Optional new Azure managed online endpoint")
    deploy.add_argument("--model", type=Path, required=True)
    deploy.add_argument("--endpoint", required=True)
    deploy.add_argument("--instance-type", required=True)
    deploy.add_argument("--output", type=Path, required=True)
    rca_azure = sub.add_parser("rca-azure-job", help="Optional Azure RCA modeling, no API keys")
    rca_azure.add_argument("--data", type=Path, required=True)
    rca_azure.add_argument("--compute", required=True)
    rca_azure.add_argument("--output", type=Path, required=True)
    rca_azure.add_argument("--gpu", action="store_true")
    for command in (azure, deploy, rca_azure):
        command.add_argument("--subscription")
        command.add_argument("--resource-group")
        command.add_argument("--workspace")
        command.add_argument("--execute", action="store_true")
        command.add_argument("--allow-public-cloud", action="store_true")
    return root


def run(args):
    match args.command:
        case "rca-run":
            import os

            commands = {
                "prepare": "rca-prepare",
                "fit": "rca-fit",
                "plan": "rca-api",
                "api": "rca-api",
                "report": "rca-evaluate",
                "azure-job": "rca-azure-job",
            }
            section = "api" if args.stage == "plan" else args.stage
            config = read_json(args.config)
            if section not in config or not isinstance(config[section], dict):
                raise ValueError(f"Missing '{section}' object in {args.config}")
            options = config[section]
            forbidden = {"execute", "allow_public_api", "allow_public_cloud"}
            if forbidden & options.keys():
                raise ValueError(
                    "Execution/transfer consent must be explicit CLI flags, not config"
                )
            if args.execute and args.stage not in ("api", "azure-job"):
                raise ValueError("--execute applies only to api and azure-job")
            argv = [commands[args.stage]]
            for key, value in options.items():
                if isinstance(value, str) and ("YOUR_" in value or "YOUR-" in value):
                    raise ValueError(f"Edit placeholder '{key}' in {args.config} first")
                if value is None or value is False:
                    continue
                if not isinstance(value, (str, int, float, bool)):
                    raise ValueError(f"Configuration option '{key}' must be a scalar")
                argv.append("--" + key.replace("_", "-"))
                if value is not True:
                    argv.append(str(value))
            if args.execute:
                argv.append("--execute")
            if args.allow_public_api:
                argv.append("--allow-public-api")
            if args.allow_public_cloud:
                argv.append("--allow-public-cloud")
            parsed = parser().parse_args(argv)
            os.environ.setdefault("OMP_NUM_THREADS", "4")
            os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
            return run(parsed)
        case "rca-prepare":
            from .rca_data import prepare

            return prepare(args.config, args.output)
        case "rca-fit":
            from .rca_models import fit

            return fit(args.data, args.output, device=args.device, offline=args.offline)
        case "rca-api":
            from .rca_api import execute, plan

            if (args.providers == "decision") != bool(args.decision_model):
                raise ValueError("Use --providers decision with --decision-model together")
            metadata = plan(
                args.data,
                args.output,
                azure_endpoint=args.azure_endpoint,
                gpt_model=args.gpt_model,
                decision_model=args.decision_model,
                reasoning_effort=args.reasoning_effort,
                max_output_tokens=args.max_output_tokens,
            )
            if args.execute:
                return execute(
                    args.output,
                    max_requests=args.max_requests,
                    openai_key_file=args.openai_key_file,
                    jev_key_file=args.jev_key_file,
                    allow_public_api=args.allow_public_api,
                    retry_rate_limits=args.retry_rate_limits,
                    min_openai_interval=args.min_openai_interval,
                    providers=("gpt", "jev") if args.providers == "both" else (args.providers,),
                )
            return {"status": "dry run; no API calls", **metadata}
        case "rca-evaluate":
            from .rca_report import evaluate

            report = evaluate(
                args.data,
                args.modeling,
                args.api,
                args.output,
                gpt_api=args.gpt_api,
                decision_api=args.decision_api,
            )
            return {"report": str(args.output / "report.html"), "metrics": report["metrics"]}
        case "rca-azure-job":
            from .azure import rca_training_job

            return rca_training_job(args)
        case "download-models":
            from .embedding import download_models

            return download_models()
        case "jev-models":
            from .jev import available_models

            return available_models(args.key_file)
        case "cfpb":
            from .data import archive_rows, download_archive, prepare

            task = read_json(args.config)
            checksum = download_archive(task, args.archive)
            return prepare(
                archive_rows(args.archive, task["products"]),
                task,
                args.output,
                privacy="public",
                source={
                    "kind": "official_cfpb_archive",
                    "url": task["archive_url"],
                    "archive_sha256": checksum,
                    "source_url": task["source_url"],
                },
                counts={
                    "train": args.train_per_class,
                    "calibration": args.calibration_per_class,
                    "test": args.test_per_class,
                },
            )
        case "prepare":
            from .data import import_rows, prepare
            from .storage import file_digest

            return prepare(
                import_rows(args.input),
                read_json(args.task),
                args.output,
                source={"kind": "private_import", "sha256": file_digest(args.input)},
            )
        case "embed":
            from .embedding import embed_dataset

            return embed_dataset(
                args.data,
                args.output,
                cache=args.cache,
                device=args.device,
                offline=args.offline,
                batch_size=args.batch_size,
                threads=args.threads,
            )
        case "train":
            from .training import train

            metadata = train(
                args.data,
                args.embeddings,
                args.output,
                form=args.form,
                folds=args.folds,
                max_epochs=args.max_epochs,
                offline=args.offline,
            )
            return {
                "model": str(args.output),
                "form": metadata["form"],
                "training_seconds": metadata["training_seconds"],
                "reload_verified": metadata["reload_verified"],
                "training_report": metadata["training_report"],
            }
        case "evaluate":
            from .evaluation import evaluate

            report = evaluate(
                args.data,
                args.embeddings,
                args.model,
                args.output,
                neighbors=args.neighbors,
                jev=args.jev,
                fresh_device=args.fresh_device,
                fresh_limit=args.fresh_limit,
            )
            return {
                "report": str(args.output / "report.html"),
                "metrics": {
                    name: {key: metric[key] for key in ("n", "accuracy", "macro_f1")}
                    for name, metric in report["metrics"].items()
                },
                "jev_status": report["jev"]["status"],
            }
        case "jev":
            from .jev import execute, plan

            metadata, _ = plan(
                args.data,
                args.embeddings,
                args.output,
                model=args.model,
                mode=args.mode,
                limit=args.limit,
                neighbors=args.neighbors,
            )
            if args.execute:
                return execute(
                    args.output,
                    allow_public_api=args.allow_public_api,
                    max_requests=args.max_requests,
                    key_file=args.key_file,
                )
            return {"status": "dry run; no API calls", **metadata}
        case "export":
            from .training import export_model

            metadata = export_model(
                args.model,
                args.output,
                bundle_reader=args.bundle_reader,
                offline=not args.allow_download,
            )
            return {
                "model": str(args.output),
                "privacy": metadata["privacy"],
                "bundled_reader": bool(metadata.get("bundled_reader")),
            }
        case "predict":
            from .training import Predictor

            predictor = Predictor(args.model, device=args.device, offline=not args.allow_download)
            return predictor.predict(read_json(args.input)["texts"])
        case "serve":
            import uvicorn

            from .serving import create_app

            app = create_app(args.model, device=args.device, offline=not args.allow_download)
            uvicorn.run(app, host=args.host, port=args.port, access_log=False)
        case "azure-job":
            from .azure import training_job

            return training_job(args)
        case "azure-deploy":
            from .azure import deploy_model

            return deploy_model(args)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print(f"venn-lab: {error}", file=sys.stderr)
        return 2
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
