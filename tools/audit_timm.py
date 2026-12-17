#!/usr/bin/env python3
"""Structural timm/Reconstructor audit. No training, inference, or weight downloads."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ISSUES = {
    "opaque_block", "unrecognized_layer", "exact_dispatch_missing",
    "explicitly_unimplemented", "unsupported_padding", "fallback_only",
}


def dispatch_policy(source):
    """Read exact-class match cases from the actual reconstruction implementation."""
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "get_reco_module")
    match = next(n for n in ast.walk(function) if isinstance(n, ast.Match))
    if ast.unparse(match.subject) != "module.__class__":
        raise ValueError("Reconstructor dispatch changed; update audit policy first")
    handlers, unimplemented = set(), set()
    for case in match.cases:
        values = {ast.unparse(n.value) for n in ast.walk(case.pattern)
                  if isinstance(n, ast.MatchValue)}
        handlers.update(values)
        if any(isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)
               and isinstance(n.exc.func, ast.Name) and n.exc.func.id == "NotImplementedError"
               for statement in case.body for n in ast.walk(statement)):
            # Conditional configuration errors are checked separately.
            if case.body and isinstance(case.body[0], ast.Raise):
                unimplemented.update(values)
    return handlers, unimplemented


def qualified(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def analyze_model(model, nn, components, reconstruction):
    source = (ROOT / "reconstructions/reconstruction.py").read_text()
    names, missing = dispatch_policy(source)

    def resolve(name):
        prefix, attr = name.split(".", 1)
        return getattr({"nn": nn, "components": components}[prefix], attr)

    handlers = {resolve(n) for n in names}
    unimplemented = {resolve(n) for n in missing}
    # These are only activation-fallback candidates, never proof of inversion.
    activations = {getattr(nn, name) for name in (
        "ReLU", "ReLU6", "GELU", "SiLU", "Sigmoid", "Tanh", "Hardswish",
        "Hardsigmoid", "ELU", "SELU", "CELU", "Softplus", "Softsign",
        "LeakyReLU", "PReLU", "Mish", "Hardtanh", "Identity",
    ) if hasattr(nn, name)}
    routed = reconstruction.WEIGHT_LAYERS + reconstruction.PADDING_LAYERS + (nn.Flatten, nn.Unflatten)
    effective = {}

    def walk_layout(parent, prefix=""):
        # Same traversal boundaries as get_conet_layout; inspect hidden children separately below.
        for name, child in parent.named_children():
            path = f"{prefix}.{name}" if prefix else name
            effective[path] = True
            if isinstance(child, nn.Sequential):
                walk_layout(child, path)
            elif isinstance(child, components.Parallel):
                for index, block in enumerate(child.blocks):
                    walk_layout(block, f"{path}.{index}")

    walk_layout(model)
    rows = []
    for path, layer in model.named_modules(remove_duplicate=False):
        if not path:
            continue
        cls = type(layer)
        route = "activation_fallback"
        detail = ""
        if isinstance(layer, (nn.Sequential, components.Parallel)):
            status, route = "recognized_container", "recursive"
        elif isinstance(layer, routed):
            route = "get_reco_module"
            if cls in unimplemented:
                status = "explicitly_unimplemented"
                detail = "The exact handler raises NotImplementedError."
            elif cls not in handlers and cls is not nn.Identity:
                status = "exact_dispatch_missing"
                detail = "isinstance routes here, but exact-class dispatch has no handler."
            elif isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) and isinstance(layer.padding, str):
                status = "unsupported_padding"
                detail = "Reconstructor requires integer convolution padding."
            else:
                status = "recognized_candidate"
                detail = "Shape-dependent inverse construction has not been executed."
        elif list(layer.children()):
            status = "opaque_block"
            detail = "Custom block is treated as an activation, not recursively decomposed."
        elif cls in activations:
            status = "activation_candidate"
            detail = "Activation fallback; parameters and inverse semantics are not validated."
            # Layout stores the class and later calls it with no arguments.
            try:
                cls()
            except Exception as exc:
                status = "fallback_only"
                detail = f"Zero-argument activation construction fails: {type(exc).__name__}: {exc}"
        else:
            status = "unrecognized_layer"
            detail = "No explicit layout route; falls through as an activation (also affects normalization/dropout)."
        rows.append({"path": path, "type": qualified(cls), "status": status,
                     "reached_by_layout": path in effective, "route": route, "detail": detail})
    return rows


def worker(name, device, destination):
    result = {"model": name, "status": "error", "layers": [], "device": device}
    started = time.monotonic()
    try:
        sys.path.insert(0, str(ROOT))
        import torch
        import timm
        components = importlib.import_module("reconstructions.components")
        reconstruction = importlib.import_module("reconstructions.reconstruction")
        result.update(timm_version=timm.__version__, torch_version=torch.__version__)
        # Meta avoids allocating potentially billions of parameters. No automatic CPU retry.
        with torch.device(device):
            model = timm.create_model(name, pretrained=False)
            result["layers"] = analyze_model(model, torch.nn, components, reconstruction)
        result["root_type"] = qualified(type(model))
        result["status"] = "gaps_found" if any(r["status"] in ISSUES for r in result["layers"]) else "structural_candidate"
        result["graph_status"] = "unverified"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(time.monotonic() - started, 3)
    destination.write_text(json.dumps(result, indent=2) + "\n")


def aggregate(results):
    groups = {}
    for result in results:
        for layer in result.get("layers", []):
            if layer["status"] not in ISSUES:
                continue
            key = (layer["type"], layer["status"])
            group = groups.setdefault(key, {"type": key[0], "status": key[1], "instances": 0,
                                           "models": set(), "reached_instances": 0, "examples": []})
            group["instances"] += 1
            group["models"].add(result["model"])
            group["reached_instances"] += int(layer["reached_by_layout"])
            if len(group["examples"]) < 5:
                group["examples"].append(f'{result["model"]}:{layer["path"]}')
    output = []
    for group in groups.values():
        group["models"] = sorted(group["models"])
        group["model_count"] = len(group["models"])
        output.append(group)
    return sorted(output, key=lambda g: (-g["model_count"], g["type"], g["status"]))


def write_reports(output, results, metadata):
    gaps = aggregate(results)
    payload = {"metadata": metadata, "missing_layers": gaps, "models": results}
    temporary = output / "report.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(output / "report.json")
    with (output / "missing_layers.csv").open("w", newline="") as handle:
        fields = ["type", "status", "model_count", "instances", "reached_instances", "models", "examples"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for gap in gaps:
            writer.writerow({**gap, "models": ";".join(gap["models"]), "examples": ";".join(gap["examples"])})
    with (output / "models.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "status", "layer_occurrences", "issue_occurrences", "error"])
        for result in results:
            layers = result.get("layers", [])
            writer.writerow([result["model"], result["status"], len(layers),
                             sum(r["status"] in ISSUES for r in layers), result.get("error", "")])
    failed = sum(r["status"] in {"error", "timeout"} for r in results)
    lines = ["# timm / Reconstructor: Strukturanalyse", "",
             f"timm: {metadata['timm_version']}; analysiert: {len(results)} / {metadata['selected_models']}; Fehler/Timeouts: {failed}.",
             "", "Keine Aussage über Rekonstruktionsqualität oder vollständige Laufzeitkompatibilität.",
             "Funktionale Operationen im forward (Addition, reshape, Token-Verarbeitung usw.) wurden nicht geprüft.",
             "Nicht erreichte Untermodule werden inventarisiert, aber vom aktuellen Layout nicht einzeln verarbeitet.",
             "", "| Schichttyp | Befund | Modelle | Vorkommen | Im Layout erreicht |", "|---|---|---:|---:|---:|"]
    lines.extend(f"| {g['type']} | {g['status']} | {g['model_count']} | {g['instances']} | {g['reached_instances']} |" for g in gaps)
    lines += ["", "Details und alle betroffenen Modelle: `missing_layers.csv` und `report.json`.", "",
              "## Nicht analysierte Modelle", ""]
    lines.extend(f"- `{r['model']}`: {r.get('error', r['status'])}" for r in results if r["status"] in {"error", "timeout"})
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def project_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Output must remain inside {ROOT}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", default="", help="timm model wildcard; default: all models")
    parser.add_argument("--output", default=str(ROOT / "audit_results"))
    parser.add_argument("--device", choices=["meta", "cpu"], default="meta")
    parser.add_argument("--timeout", type=float, default=120, help="Seconds per model, including imports")
    parser.add_argument("--limit", type=int, help="Optional maximum number of models")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.device, project_path(args.result))
        return
    if args.timeout <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("timeout and limit must be positive")
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Output directory must be empty; choose a new --output directory")
    # Restrict caches and temporary files to the project before importing third-party libraries.
    cache = output / "cache"
    cache.mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", HF_HOME=str(cache / "hf"), TORCH_HOME=str(cache / "torch"),
               XDG_CACHE_HOME=str(cache), TMPDIR=str(cache))
    os.environ.update({k: env[k] for k in ("HF_HUB_OFFLINE", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR")})
    try:
        import timm
    except ImportError as exc:
        parser.error(f"timm and its dependencies must be installed: {exc}")
    names = timm.list_models(filter=args.filter, include_tags=False)
    if args.limit:
        names = names[:args.limit]
    if not names:
        parser.error("No models match the requested filter")
    source = (ROOT / "reconstructions/reconstruction.py").read_bytes()
    metadata = {"timm_version": timm.__version__, "selected_models": len(names), "filter": args.filter,
                "device": args.device, "timeout_seconds": args.timeout,
                "reconstructor_sha256": hashlib.sha256(source).hexdigest(),
                "scope": "structural only; no forward pass, training, weights, or quality assessment"}
    (output / "manifest.json").write_text(json.dumps({**metadata, "models": names}, indent=2) + "\n")
    models_dir = output / "per_model"
    models_dir.mkdir()
    results = []
    for index, name in enumerate(names, 1):
        destination = models_dir / f"{index:05d}.json"
        log = models_dir / f"{index:05d}.log"
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", name,
                   "--device", args.device, "--result", str(destination)]
        try:
            with log.open("w") as handle:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                         stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
            if process.returncode != 0:
                result = {"model": name, "status": "error", "layers": [],
                          "error": f"Worker exit {process.returncode}; see {log.name}"}
            elif destination.exists():
                result = json.loads(destination.read_text())
            else:
                result = {"model": name, "status": "error", "layers": [], "error": "Worker produced no report"}
        except subprocess.TimeoutExpired:
            result = {"model": name, "status": "timeout", "layers": [], "error": f"Exceeded {args.timeout}s"}
        destination.write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        write_reports(output, results, metadata)
        print(f"[{index}/{len(names)}] {name}: {result['status']}", flush=True)
    print(f"Reports: {output}")


if __name__ == "__main__":
    main()
