"""Read-only compatibility checks for resuming a frozen campaign."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from redrsi_serve.run_spec import (
    RunSpecError, compute_watermark, drain_ms_from_measurement,
    operating_point_declaration, spec_budget, spec_gates,
    validate_run_spec, workload_from_spec,
)


def read_object(path: Path) -> Dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RunSpecError(f"Cannot read resume checkpoint {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise RunSpecError(f"Expected a JSON object in {path}")
    return obj


def read_checkpoint(run_dir: Path) -> Dict[str, Any]:
    checkpoint = read_object(run_dir / "shared_board.json")
    baseline = checkpoint.get("baseline_tok_s")
    if (type(baseline) not in (int, float) or not math.isfinite(baseline) or baseline <= 0):
        raise RunSpecError("Cannot resume without a locked baseline (baseline_tok_s)")
    return checkpoint


def effective_spec(spec: Dict[str, Any], *, historical: bool = False) -> Dict[str, Any]:
    """Resolve only documented defaults. Preserve extensions and CLI budget ownership."""
    effective = copy.deepcopy(spec)
    if historical:
        # Defaults before boards started recording effective_run_spec. Do not
        # silently reinterpret these checkpoints if current defaults change.
        client = spec["operating_point"]["client_concurrency"]
        effective["operating_point"] = {"requests": 5 * client, "admission_per_replica": client,
                                        **spec["operating_point"]}
        effective["workload"] = {"workload_mode": "online", "ignore_eos": True, **(spec.get("workload") or {})}
        effective["gates"] = {"gain_multiplier": 2.0, "drift_floor_pct": 3.0,
                              "track_regression_cap_pct": 25.0, "drift_backstop_trials": 100,
                              "adaptive_repeats": False, **(spec.get("gates") or {})}
        if "budget" in spec:
            effective["budget"] = {"wall_minutes": 0.0, "max_no_adopt": 0, "max_invalid_retries": 2,
                                   **(spec.get("budget") or {})}
    else:
        effective["operating_point"] = operating_point_declaration(spec)
        effective["workload"] = workload_from_spec(spec)
        effective["gates"] = spec_gates(spec)
        effective["gates"].setdefault("adaptive_repeats", False)
        if "budget" in spec:
            effective["budget"] = spec_budget(spec)
    if effective["gates"]["adaptive_repeats"]:
        effective["gates"].setdefault("adaptive_min_gain_pct", 0.0)
    return effective


def _differences(old: Any, new: Any, path: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        paths = []
        for key in sorted(old.keys() | new.keys()):
            child = f"{path}.{key}" if path else key
            if key not in old or key not in new:
                value = old[key] if key in old else new[key]
                if isinstance(value, dict) and value:
                    paths.extend(_differences({}, value, child))
                else:
                    paths.append(child)
            else:
                paths.extend(_differences(old[key], new[key], child))
        return paths
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [p for i, (a, b) in enumerate(zip(old, new))
                for p in _differences(a, b, f"{path}[{i}]")]
    # JSON true and 1 compare equal in Python but are distinct policy settings.
    if old != new or isinstance(old, bool) != isinstance(new, bool):
        return [path]
    return []


def _check_12_evidence(spec: Dict[str, Any], op: Dict[str, Any]) -> None:
    """Never infer a drain or feasibility decision from a single average."""
    error = "RunSpec 1.2 requires matching {}. Start a new stage with a fresh baseline."
    windows = op.get("baseline_windows")
    if not isinstance(windows, list) or len(windows) != 3:
        raise RunSpecError(error.format("three-window baseline_windows"))
    feasible = []
    for i, window in enumerate(windows):
        if not isinstance(window, dict) or drain_ms_from_measurement(window) is None:
            raise RunSpecError(error.format(f"baseline_windows[{i}] drain"))
        result = compute_watermark(window, spec["slo"])
        if not result["available"]:
            raise RunSpecError(error.format(f"baseline_windows[{i}] watermark"))
        feasible.append(result["feasible"])
    champion = op.get("champion_snapshot")
    drain = champion.get("drain_ms") if isinstance(champion, dict) else None
    if (type(drain) not in (int, float) or not math.isfinite(drain) or drain <= 0
            or not compute_watermark(champion, spec["slo"])["available"]
            or type(op.get("champion_all_feasible")) is not bool):
        raise RunSpecError(error.format("champion_snapshot and champion_all_feasible"))
    decl = operating_point_declaration(spec)
    expected = {k: decl[k] for k in ("client_concurrency", "requests", "admission_per_replica")}
    expected.update(baseline_all_feasible=all(feasible), effective_slo=spec["slo"])
    for key in ("isl", "osl"):
        expected["expected_" + key] = (spec.get("workload") or {}).get(key)
    if "expected_serving_width" in decl:
        expected["serving_width"] = decl["expected_serving_width"]
    for key, value in expected.items():
        if _differences(value, op.get(key)):
            raise RunSpecError(error.format(f"operating_point.{key}"))


def resume_spec(raw: Any, op: Any) -> Dict[str, Any]:
    """Migrate a copy only when the checkpoint already has 1.3 measurement evidence."""
    if not isinstance(raw, dict):
        raise RunSpecError("Saved run_spec must be an object")
    if not isinstance(op, dict) or not op:
        raise RunSpecError("Missing saved OperatingPoint. Start a new stage with a fresh baseline.")
    spec = copy.deepcopy(raw)
    version = spec.get("spec_version")
    if version == "1.2":
        spec["spec_version"] = "1.3"
        validate_run_spec(spec)
        _check_12_evidence(spec, op)
    elif version != "1.3":
        raise RunSpecError(f"Unsupported resume spec_version={version!r}. "
                           "Start a new stage with a fresh baseline.")
    return validate_run_spec(spec)


def check_contract(checkpoint: Dict[str, Any], requested: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the saved policy, never replace it with a caller's equivalent spelling."""
    raw = checkpoint.get("run_spec")
    if raw is None:
        if requested is not None:
            raise RunSpecError("Cannot attach a RunSpec to a legacy run. Start a new stage.")
        return None
    saved = resume_spec(raw, checkpoint.get("operating_point"))
    if requested is None:
        raise RunSpecError("The frozen RunSpec is missing. Supply the original --run-spec to resume.")
    current = effective_spec(saved)
    # Older boards predate the explicit snapshot. Use the 1.3 defaults for those.
    frozen = checkpoint.get("effective_run_spec")
    if frozen is None:
        frozen = effective_spec(saved, historical=True)
    if not isinstance(frozen, dict):
        raise RunSpecError("Invalid effective_run_spec in checkpoint")
    validate_run_spec(frozen)
    op = checkpoint["operating_point"]
    gates = frozen.get("gates") or {}
    for key in ("adaptive_repeats", "benchmark_timeout_factor", "track_regression_cap_pct"):
        default = False if key == "adaptive_repeats" else None
        if key == "track_regression_cap_pct" and key not in op:
            continue  # Older checkpoints derive this from the frozen policy on restore.
        if _differences(op.get(key, default), gates.get(key, default)):
            raise RunSpecError(f"Saved OperatingPoint conflicts with gates.{key}. Start a new stage.")
    candidate = effective_spec(requested)
    # Only inherit defaults absent from both documents. Explicit overrides,
    # removed fields, and unknown extension keys must still compare normally.
    for group in ("workload", "operating_point", "gates", "budget"):
        for key in (frozen.get(group) or {}).keys() & (current.get(group) or {}).keys():
            if key not in (saved.get(group) or {}):
                current[group][key] = frozen[group][key]
                if key in candidate.get(group, {}) and key not in (requested.get(group) or {}):
                    candidate[group][key] = frozen[group][key]
    changes = _differences(frozen, candidate) + _differences(frozen, current)
    if changes:
        raise RunSpecError("Resume would change the frozen RunSpec at " + ", ".join(sorted(set(changes)))
                           + ". Restore the original settings or start a new stage with a fresh baseline.")
    if _differences(frozen, effective_spec(saved)):
        # A controller default changed. Pin the saved values if still representable.
        if _differences(frozen, effective_spec(frozen)):
            raise RunSpecError("Cannot reproduce saved RunSpec defaults. Start a new stage.")
        return copy.deepcopy(frozen)
    return saved
