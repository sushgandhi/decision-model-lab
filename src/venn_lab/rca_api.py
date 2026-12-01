import json
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

from .jev import ENDPOINT, append_event, latest_events, load_api_key, validate_answer
from .rca_data import FAULTS, REPOSITORY, REVISION, load_prepared
from .storage import fingerprint, read_json, read_jsonl, write_json, write_jsonl

OPENAI_ENDPOINT = "https://api.openai.com/v1/responses"
AZURE_SCOPE = "https://ai.azure.com/.default"
DECISION_SCOPE = "https://cognitiveservices.azure.com/.default"


def azure_response_endpoint(value):
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or parts.username
        or parts.password
        or parts.port
        or parts.query
        or parts.fragment
        or not re.fullmatch(
            r"[a-z0-9][a-z0-9-]{0,62}\.(openai\.azure\.com|services\.ai\.azure\.com)",
            parts.hostname or "",
        )
        or parts.path.rstrip("/") not in ("", "/openai/v1")
    ):
        raise ValueError(
            "Use an HTTPS Azure OpenAI/Foundry resource URL, optionally ending /openai/v1"
        )
    return f"https://{parts.hostname}/openai/v1/responses"


def azure_decision_endpoint(value):
    root = azure_response_endpoint(value).removesuffix("/openai/v1/responses")
    return f"{root}/providers/microsoft/v1/systemone"


def entra_credential():
    try:
        from azure.identity import DefaultAzureCredential
    except ImportError as error:
        raise ValueError("Install .[azure] for Microsoft Entra authentication") from error
    return DefaultAzureCredential()


def entra_token(credential, scope=AZURE_SCOPE):
    try:
        return credential.get_token(scope).token
    except Exception:
        raise ValueError(
            "Entra authentication failed; run az login or configure a managed identity"
        ) from None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Provider redirect refused; credentials are not forwarded")


def post_json(endpoint, body, bearer):
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"},
    )
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=600) as stream:
        return json.load(stream)


def requests_for(case, manifest):
    packets = [json.loads(c["text"]) for c in case["candidates"]]
    state = {
        "context_max_shifts": packets[0]["context_max_shifts"],
        "candidates": [
            {"component": p["component"], "measurements": p["measurements"]} for p in packets
        ],
    }
    components = {
        p["component"]: f"Candidate component {p['component']}; see its measurements."
        for p in packets
    }
    config = manifest["config"]
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "component": {"type": "string", "enum": list(components)},
            "fault": {"type": "string", "enum": list(FAULTS)},
        },
        "required": ["component", "fault"],
    }
    return {
        "gpt": {
            "model": config["openai_model"],
            "store": False,
            "reasoning": {"effort": config["reasoning_effort"]},
            "max_output_tokens": config["max_output_tokens"],
            "instructions": manifest["instructions"] + " Fault families: " + json.dumps(FAULTS),
            "input": json.dumps(state, separators=(",", ":"), sort_keys=True),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "diagnosis",
                    "strict": True,
                    "schema": schema,
                }
            },
        },
        "jev": {
            "model": config["jev_model"],
            "state": state,
            "questions": {
                "component": {
                    "type": "choice",
                    "instructions": manifest["instructions"] + " Select the root-cause component.",
                    "criteria": components,
                },
                "fault": {
                    "type": "choice",
                    "instructions": manifest["instructions"] + " Select the injected fault family.",
                    "criteria": FAULTS,
                },
            },
        },
    }


def plan(
    data,
    output,
    *,
    azure_endpoint=None,
    gpt_model=None,
    decision_model=None,
    reasoning_effort=None,
    max_output_tokens=None,
):
    manifest, cases, _ = load_prepared(data)
    backend = None
    if decision_model:
        if not azure_endpoint or any(
            value is not None for value in (gpt_model, reasoning_effort, max_output_tokens)
        ):
            raise ValueError("Decision needs an Azure endpoint and no GPT-specific options")
        backend = {
            "type": "azure_entra",
            "endpoint": azure_decision_endpoint(azure_endpoint),
            "scope": DECISION_SCOPE,
        }
    elif azure_endpoint:
        if not gpt_model:
            raise ValueError("Azure needs --gpt-model with your deployment name")
        backend = {"type": "azure_entra", "endpoint": azure_response_endpoint(azure_endpoint)}
    config = dict(manifest["config"])
    if gpt_model:
        config["openai_model"] = gpt_model
    if reasoning_effort is not None:
        if reasoning_effort not in ("omit", "none", "low", "medium", "high", "xhigh", "max"):
            raise ValueError("Unsupported reasoning effort")
        config["reasoning_effort"] = reasoning_effort
    if max_output_tokens is not None:
        if not 16 <= max_output_tokens <= 128000:
            raise ValueError("max-output-tokens must be 16..128000")
        config["max_output_tokens"] = max_output_tokens
    request_manifest = {**manifest, "config": config}
    test = sorted((c for c in cases if c["split"] == "test"), key=lambda c: c["id"])
    requests = []
    for case in test:
        bodies = requests_for(case, request_manifest)
        if decision_model:
            bodies = {"decision": {**bodies["jev"], "model": decision_model}}
        for provider, body in bodies.items():
            if backend and not decision_model and provider != "gpt":
                continue
            if provider == "gpt" and config["reasoning_effort"] == "omit":
                body.pop("reasoning")
            identity = [case["id"], provider, body]
            if backend:
                identity.append(backend)
            requests.append(
                {
                    "id": case["id"],
                    "provider": provider,
                    "request": body,
                    "key": fingerprint(identity),
                }
            )
    metadata = {
        "format": "rcaeval-api-v1",
        "privacy": "public",
        "source": manifest["source"],
        "prepared_sha256": fingerprint(manifest),
        "test_ids": [c["id"] for c in test],
        "planned_requests": len(requests),
        "request_fingerprint": fingerprint(requests),
        "information_access": "Zero-shot, identical numeric evidence; no retrieval or telemetry tools.",
    }
    if backend:
        metadata["decision_backend" if decision_model else "gpt_backend"] = backend
    output = Path(output)
    if output.exists():
        if read_json(output / "plan.json") != metadata:
            raise ValueError("Existing RCA API plan differs; choose another output")
    else:
        output.mkdir(parents=True)
        write_jsonl(output / "requests.jsonl", requests)
        write_json(output / "plan.json", metadata)
    return metadata


def validate(response, item):
    if item["provider"] in ("jev", "decision"):
        results = {
            name: validate_answer(
                {**response, "answers": {"category": response["answers"][name]}},
                question["criteria"],
            )
            for name, question in item["request"]["questions"].items()
        }
        return {
            "component": results["component"]["prediction"],
            "fault": results["fault"]["prediction"],
            "probabilities": {name: r["probabilities"] for name, r in results.items()},
            "resolved_model": response["model"],
            "usage": response["usage"],
        }
    if response.get("status") != "completed":
        raise ValueError("OpenAI response incomplete or refused")
    text = "".join(
        part["text"]
        for output in response["output"]
        if output["type"] == "message"
        for part in output["content"]
        if part["type"] == "output_text"
    )
    answer = json.loads(text)
    properties = item["request"]["text"]["format"]["schema"]["properties"]
    if set(answer) != {"component", "fault"} or any(
        answer[name] not in properties[name]["enum"] for name in properties
    ):
        raise ValueError("OpenAI diagnosis does not match the requested candidates/faults")
    if not isinstance(response.get("model"), str) or not response["model"]:
        raise ValueError("OpenAI did not identify its resolved model")
    usage = response["usage"]
    if any(
        type(usage.get(k)) is not int or usage[k] < 0 for k in ("input_tokens", "output_tokens")
    ):
        raise ValueError("Invalid OpenAI usage")
    return {**answer, "resolved_model": response["model"], "usage": usage}


def execute(output, **options):
    with ExitStack() as stack:
        return _execute(output, stack=stack, **options)


def _execute(
    output,
    *,
    stack,
    max_requests,
    openai_key_file=None,
    jev_key_file=None,
    allow_public_api=False,
    transport=None,
    retry_rate_limits=False,
    min_openai_interval=10.0,
    providers=("gpt", "jev"),
):
    output = Path(output)
    metadata = read_json(output / "plan.json")
    if (
        not allow_public_api
        or max_requests < 1
        or not 0 <= min_openai_interval <= 600
        or not providers
        or not set(providers) <= {"gpt", "jev", "decision"}
        or metadata.get("privacy") != "public"
        or metadata.get("source")
        != {"kind": "pinned_rcaeval", "repository": REPOSITORY, "revision": REVISION}
    ):
        raise ValueError(
            "Execution needs pinned public RCA data, explicit consent and a request cap"
        )
    requests = list(read_jsonl(output / "requests.jsonl"))
    if fingerprint(requests) != metadata["request_fingerprint"]:
        raise ValueError("API request plan changed")
    backends = {name: metadata.get(f"{name}_backend") for name in ("gpt", "decision")}
    for provider, backend in backends.items():
        if not backend:
            continue
        endpoint = backend.get("endpoint", "")
        if provider == "decision":
            base = endpoint.removesuffix("/providers/microsoft/v1/systemone")
            valid = (
                azure_decision_endpoint(base) == endpoint and backend.get("scope") == DECISION_SCOPE
            )
        else:
            valid = azure_response_endpoint(endpoint.removesuffix("/responses")) == endpoint
        if backend.get("type") != "azure_entra" or not valid:
            raise ValueError("Invalid Azure backend")
    for item in requests:
        backend = backends.get(item["provider"])
        if item["provider"] not in ("gpt", "jev", "decision") or (
            item["provider"] == "decision" and not backend
        ):
            raise ValueError("Invalid provider or missing Decision Azure backend")
        identity = [item["id"], item["provider"], item["request"]]
        if backend:
            identity.append(backend)
        if item["key"] != fingerprint(identity):
            raise ValueError("API request identity changed")
    journal = output / "results.jsonl"
    previous = latest_events(journal)

    def request_key(event):
        return event.get("request_key", event["key"])

    if not {request_key(e) for e in previous.values()} <= {r["key"] for r in requests}:
        raise ValueError("Journal contains results from another plan")
    latest = {request_key(e): e for e in previous.values()}
    pending = []
    for item in requests:
        prior = latest.get(item["key"])
        if item["provider"] in providers and (
            not prior
            or (
                retry_rate_limits
                and prior["status"] == "error"
                and prior.get("error") == "HTTP 429"
                and prior.get("provider_error_code") != "insufficient_quota"
            )
        ):
            pending.append(item)
    providers = {r["provider"] for r in pending}
    keys = {}
    credential = None
    if not transport and len(previous) < max_requests:
        for provider in ("gpt", "decision"):
            if provider not in providers:
                continue
            backend = backends[provider]
            if backend:
                if credential is None:
                    credential = stack.enter_context(entra_credential())
                entra_token(credential, DECISION_SCOPE if provider == "decision" else AZURE_SCOPE)
            else:
                keys["gpt"] = (
                    load_api_key(openai_key_file)
                    if openai_key_file
                    else load_api_key_from_environment()
                )
        if "jev" in providers:
            keys["jev"] = load_api_key(jev_key_file)
    last_openai = None
    for item in pending:
        if len(previous) >= max_requests:
            break
        if not transport and item["provider"] == "gpt":
            if last_openai is not None:
                time.sleep(max(0.0, min_openai_interval - (time.monotonic() - last_openai)))
            last_openai = time.monotonic()
        attempt = sum(request_key(e) == item["key"] for e in previous.values())
        event = {k: item[k] for k in ("id", "provider")}
        event["request_key"] = item["key"]
        event["key"] = fingerprint([item["key"], attempt]) if attempt else item["key"]
        event["status"] = "started"
        append_event(journal, event)
        start = time.perf_counter()
        try:
            if transport:
                response = transport(item["provider"], item["request"])
            else:
                is_gpt = item["provider"] == "gpt"
                backend = backends.get(item["provider"])
                endpoint = (
                    backend["endpoint"] if backend else (OPENAI_ENDPOINT if is_gpt else ENDPOINT)
                )
                bearer = (
                    entra_token(
                        credential,
                        DECISION_SCOPE if item["provider"] == "decision" else AZURE_SCOPE,
                    )
                    if backend
                    else keys[item["provider"]]
                )
                response = post_json(endpoint, item["request"], bearer)
            event.update(validate(response, item), status="ok")
        except urllib.error.HTTPError as error:
            event.update(status="error", error=f"HTTP {error.code}")
            try:
                details = json.loads(error.read(8192)).get("error", {})
                for code in (details.get("code"), details.get("type")):
                    if code in ("rate_limit_exceeded", "insufficient_quota"):
                        event["provider_error_code"] = code
                        break
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        except (OSError, ValueError, KeyError, TypeError) as error:
            event.update(status="error", error=type(error).__name__)
        event["latency_seconds"] = time.perf_counter() - start
        append_event(journal, event)
        previous[event["key"]] = event
        latest[item["key"]] = event
        if event["status"] != "ok":
            break
    summary = {
        "planned": len(requests),
        "attempted_including_uncertain": len(previous),
        "successful": sum(e["status"] == "ok" for e in latest.values()),
        "failed_or_uncertain": sum(e["status"] != "ok" for e in latest.values()),
        "failed_or_uncertain_attempts": sum(e["status"] != "ok" for e in previous.values()),
        "max_requests_total": max_requests,
        "min_openai_interval_seconds": min_openai_interval,
        "errors": [
            {k: e[k] for k in ("provider", "error", "provider_error_code") if k in e}
            for e in latest.values()
            if e["status"] != "ok"
        ],
        "providers": {
            provider: {
                "attempted": sum(e["provider"] == provider for e in previous.values()),
                "resolved_models": sorted(
                    {
                        e["resolved_model"]
                        for e in previous.values()
                        if e["provider"] == provider and e["status"] == "ok"
                    }
                ),
                "usage": {
                    k: sum(
                        e.get("usage", {}).get(k, 0)
                        for e in previous.values()
                        if e["provider"] == provider
                    )
                    for k in ("input_tokens", "output_tokens")
                },
            }
            for provider in (
                "gpt",
                "jev",
                *(("decision",) if any(r["provider"] == "decision" for r in requests) else ()),
            )
        },
    }
    write_json(output / "execution.json", summary)
    return summary


def load_api_key_from_environment():
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key or any(c.isspace() for c in key) or len(key) > 8192:
        raise ValueError("Provide --openai-key-file or OPENAI_API_KEY")
    return key
