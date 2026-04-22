"""CLI evaluator for ARC-AGI single-task evolution (train set = fitness).

Invocation (issued by ShinkaEvolve JobScheduler):
    python evaluate.py --program_path <path> --results_dir <dir> \\
        --task_file evaluation --task_num 0 \\
        --data_root /home/azrsadmin/multiagent/data/arc-prize-2025

Mirrors OpenEvolve's examples/arc_benchmark/evaluator.py::evaluate so that the
fitness numbers are directly comparable across the two frameworks:

- Abort-on-missing-function: combined_score=0.0 immediately if either
  transform_grid_attempt_{1,2} is missing.
- Abort-on-non-ndarray: on the FIRST train example, if either attempt returns
  non-ndarray, combined_score=0.0 is returned immediately.
- Exceptions from LLM-generated code propagate (no per-attempt try/except); the
  top-level wrapper records combined_score=0.0 in metrics.json so Shinka gets a
  valid file even on crashes.
- Per-example flat keys `train_example_{i}_pass_at_2` and
  `train_example_{i}_attempt_{j}` go into `public` (name parity with OpenEvolve).
- Failure artifacts (error_type, error_message, suggestion) mirror OpenEvolve's
  extract_failure_artifacts exactly; serialized into `text_feedback` (string) so
  LLM sees them when evo_config.use_text_feedback=True.

metrics.json top-level keys read by shinka/core/async_runner.py:1180-1183:
    combined_score, public, private, text_feedback
"""

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any, Dict

import numpy as np

from arc_eval_lib import (
    extract_failure_artifacts,
    load_program,
    load_task,
    pass_at_2_multi,
    required_functions_present,
)


def _empty_result() -> Dict[str, Any]:
    return {
        "combined_score": 0.0,
        "public": {"runs_successfully": 0.0},
        "private": {},
        "text_feedback": "",
    }


def _return_error(
    msg_key: str,
    error_type: str,
    error_message: str,
    suggestion: str,
) -> Dict[str, Any]:
    r = _empty_result()
    r["public"]["error"] = msg_key
    r["text_feedback"] = (
        f"error_type: {error_type}\n"
        f"error_message: {error_message}\n"
        f"suggestion: {suggestion}"
    )
    return r


def evaluate_train(
    program_path: str, task_file: str, task_num: int, data_root: str
) -> Dict[str, Any]:
    # Stage 1: load program
    try:
        program = load_program(program_path)
    except Exception as e:
        return _return_error(
            msg_key="program_load_error",
            error_type="ProgramLoadError",
            error_message=f"Failed to import program: {type(e).__name__}: {e}",
            suggestion="Ensure the generated program is valid Python.",
        )

    if not required_functions_present(program):
        return _return_error(
            msg_key="missing_required_functions",
            error_type="MissingFunction",
            error_message=(
                "Stage 1: Program is missing required "
                "'transform_grid_attempt_1' and 'transform_grid_attempt_2' functions."
            ),
            suggestion=(
                "Make sure your program includes functions named "
                "'transform_grid_attempt_1' and 'transform_grid_attempt_2' that take a "
                "2D numpy array and return a 2D numpy array."
            ),
        )

    # Stage 2: load task
    task_id, task = load_task(data_root, task_file, task_num)

    train_inputs = [np.array(ex["input"]) for ex in task["train"]]
    train_gts = [np.array(ex["output"]) for ex in task["train"]]

    train_attempts = []
    for inp in train_inputs:
        attempt_1 = program.transform_grid_attempt_1(inp)
        if not isinstance(attempt_1, np.ndarray):
            return _return_error(
                msg_key="attempt_1_invalid_return",
                error_type="InvalidReturnType",
                error_message="Stage 1: transform_grid_attempt_1 did not return a numpy array.",
                suggestion="Make sure your transform_grid_attempt_1 function returns a 2D numpy array.",
            )

        attempt_2 = program.transform_grid_attempt_2(inp)
        if not isinstance(attempt_2, np.ndarray):
            return _return_error(
                msg_key="attempt_2_invalid_return",
                error_type="InvalidReturnType",
                error_message="Stage 1: transform_grid_attempt_2 did not return a numpy array.",
                suggestion="Make sure your transform_grid_attempt_2 function returns a 2D numpy array.",
            )
        train_attempts.append([attempt_1, attempt_2])

    pass_flags, diag_list = pass_at_2_multi(train_attempts, train_gts)

    n = len(pass_flags)
    combined_score = sum(pass_flags) / n if n else 0.0

    public: Dict[str, Any] = {
        "runs_successfully": 1.0,
        "task_id": task_id,
        "num_train": n,
        "num_train_solved": sum(pass_flags),
    }

    artifacts_per_attempt: Dict[str, Dict[str, str]] = {}
    for i, (ex_pass, ex_diag) in enumerate(zip(pass_flags, diag_list)):
        public[f"train_example_{i}_pass_at_2"] = ex_pass
        for attempt_idx, attempt_diag in ex_diag.items():
            public[f"train_example_{i}_attempt_{attempt_idx}"] = attempt_diag["perfect_match"]
            if not attempt_diag["perfect_match"]:
                key = f"train_example_{i}_attempt_{attempt_idx}_diagnostics"
                artifacts_per_attempt[key] = extract_failure_artifacts(attempt_diag)

    text_feedback = _format_text_feedback(combined_score, n, artifacts_per_attempt)

    return {
        "combined_score": combined_score,
        "public": public,
        "private": {},
        "text_feedback": text_feedback,
    }


def _format_text_feedback(
    combined_score: float,
    num_train: int,
    artifacts_per_attempt: Dict[str, Dict[str, str]],
) -> str:
    if not artifacts_per_attempt:
        return f"All {num_train} train examples solved (combined_score=1.0)."
    lines = [
        f"combined_score={combined_score:.3f} over {num_train} train examples.",
        "Failing (example, attempt) diagnostics (same schema as OpenEvolve artifacts):",
    ]
    for key, art in artifacts_per_attempt.items():
        lines.append(f"- {key}:")
        lines.append(f"    error_type: {art['error_type']}")
        lines.append(f"    error_message: {art['error_message']}")
        lines.append(f"    suggestion: {art['suggestion']}")
    return "\n".join(lines)


def _numpy_safe(o):
    """Convert numpy scalars/arrays into JSON-serializable python types.

    Required because numpy 2.x renames bool_ -> bool, which json.dump refuses.
    """
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_results(results_dir: str, metrics: Dict[str, Any]) -> None:
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=_numpy_safe)
    correct_payload = {
        "correct": bool(metrics["combined_score"] == 1.0),
        "error": None
        if metrics["combined_score"] == 1.0
        else metrics.get("public", {}).get("error") or "some train examples failed",
    }
    with open(os.path.join(results_dir, "correct.json"), "w") as f:
        json.dump(correct_payload, f, indent=2, default=_numpy_safe)
    print(f"combined_score: {metrics['combined_score']}")
    print(f"public: {metrics['public']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--task_file", default="evaluation")
    ap.add_argument("--task_num", type=int, default=0)
    ap.add_argument(
        "--data_root",
        default="/home/azrsadmin/multiagent/data/arc-prize-2025",
    )
    args = ap.parse_args()

    # Top-level guard: ensure metrics.json always exists. Matches OpenEvolve's
    # abort-whole-evaluation-on-error semantics by reporting combined_score=0.
    try:
        metrics = evaluate_train(args.program_path, args.task_file, args.task_num, args.data_root)
    except Exception as e:
        tb = traceback.format_exc()
        metrics = _return_error(
            msg_key="uncaught_exception",
            error_type=type(e).__name__,
            error_message=str(e),
            suggestion="Program raised during evaluation; see traceback in text_feedback.",
        )
        metrics["text_feedback"] += f"\ntraceback:\n{tb}"
    write_results(args.results_dir, metrics)
