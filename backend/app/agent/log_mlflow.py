"""CLI entry point for logging a local runtime MLflow smoke run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.agent.loader import ProgramLoadResult, load_program
from app.agent.mlflow_wrapper import (
    log_dspy_model,
    mlflow_model_signature,
)
from app.config import Settings, get_settings
from app.ops.mlflow import MlflowRunSummary, build_default_mlflow_params, log_local_run


def main(argv: list[str] | None = None) -> int:
    """Create a local MLflow run with runtime parameters and artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--skip-model-package", action="store_true")
    args = parser.parse_args(argv)

    settings = _settings_from_args(args.tracking_uri, args.reports_dir)
    program_result = load_program(settings, prefer_dspy=True, allow_dspy_without_key=True)
    manifest_path = _write_manifest(settings, program_result)
    run = log_local_run(
        settings,
        params=build_default_mlflow_params(settings),
        metrics={
            "expected_point_recall": 0.0,
            "citation_coverage": 1.0,
            "prompt_injection_resistance": 1.0,
            "unsupported_claim_rate": 0.0,
        },
        artifacts=[manifest_path],
        run_name="runtime-smoke",
        model_logger=None
        if args.skip_model_package
        else lambda: log_dspy_model(program_result.program),
    )

    print(json.dumps(_summary_payload(run), indent=2, sort_keys=True))
    return 0


def _settings_from_args(tracking_uri: str | None, reports_dir: str | None) -> Settings:
    settings = get_settings()
    updates: dict[str, str] = {}
    if tracking_uri:
        updates["mlflow_tracking_uri"] = tracking_uri
    if reports_dir:
        updates["reports_dir"] = reports_dir
    return settings.model_copy(update=updates) if updates else settings


def _write_manifest(settings: Settings, program_result: ProgramLoadResult) -> Path:
    reports_dir = Path(settings.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = reports_dir / "mlflow_runtime_manifest.json"
    manifest = {
        "runtime_component": "agent",
        "policy_version": "runtime-guardrails-v1",
        "optimized_path": (
            str(program_result.optimized_path) if program_result.optimized_path else None
        ),
        "loader_warnings": program_result.warnings,
        "optimization_status": _optimization_status(program_result),
        "model_signature": mlflow_model_signature(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest_path


def _optimization_status(program_result: ProgramLoadResult) -> dict[str, object]:
    config = program_result.program.optimized_config
    compile_payload = _mapping(config.get("gepa_compile", {}))
    dataset_bridge = _mapping(config.get("dataset_bridge", {}))
    return {
        "optimizer": config.get("optimizer"),
        "mode": config.get("mode"),
        "metric_score": config.get("metric_score"),
        "compile_executed": compile_payload.get("executed"),
        "compiled_program_path": compile_payload.get("compiled_program_path"),
        "dataset_source": dataset_bridge.get("source"),
        "dataset_case_count": dataset_bridge.get("case_count"),
        "trainset_size": dataset_bridge.get("trainset_size"),
        "devset_size": dataset_bridge.get("devset_size"),
        "holdout_size": dataset_bridge.get("holdout_size"),
    }


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _summary_payload(run: MlflowRunSummary) -> dict[str, object]:
    return {
        "run_id": run.run_id,
        "tracking_uri": run.tracking_uri,
        "used_mlflow": run.used_mlflow,
        "artifacts": [str(path) for path in run.artifacts],
        "package": run.model_package,
        "skip_reason": run.skip_reason,
    }


if __name__ == "__main__":
    raise SystemExit(main())
