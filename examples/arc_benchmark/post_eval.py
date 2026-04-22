"""Post-evolution held-out test evaluation for ShinkaEvolve arc_benchmark.

Mirrors OpenEvolve's examples/arc_benchmark/post_evolution_eval.py byte-for-byte
in logic so both frameworks produce directly comparable numbers:

- Same required-function / invalid-return early aborts with the same error
  artifact schema (error_type, error_message, suggestion).
- Output file layout identical: {metrics: {runs_successfully, combined_score,
  test_example_{i}_pass_at_2, test_example_{i}_attempt_{j}}, artifacts: {...}}.
- Output filename also identical: best/post_evolution_evaluation_result.json.

Loads the best evolved program from {results_dir}/best/main.py (written by
ShinkaEvolveRunner._update_best_solution_async). Never read during evolution.

Standalone usage:
    python post_eval.py --results_dir results/arc_evaluation_task_0 \\
        --task_file evaluation --task_num 0 \\
        --data_root /home/azrsadmin/multiagent/data/arc-prize-2025
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from arc_eval_lib import (
    extract_failure_artifacts,
    load_program,
    load_solutions,
    load_task,
    pass_at_2_multi,
    required_functions_present,
)


def _err_payload(error_type: str, error_message: str, suggestion: str) -> Dict[str, Any]:
    return {
        "metrics": {
            "runs_successfully": 0.0,
            "combined_score": 0.0,
            "error": error_message,
        },
        "artifacts": {
            "error_type": error_type,
            "error_message": error_message,
            "suggestion": suggestion,
        },
    }


def run_post_eval(
    results_dir: str, task_file: str, task_num: int, data_root: str
) -> Dict[str, Any]:
    best_dir = Path(results_dir) / "best"
    best_program_path = best_dir / "main.py"

    if not best_program_path.exists():
        result = _err_payload(
            error_type="NoBestProgram",
            error_message=(
                f"No best program at {best_program_path}. Evolution did not "
                "produce a program with correct.json.correct=True."
            ),
            suggestion="Run evolution for more generations or verify evaluate.py.",
        )
        _write(best_dir, result)
        return result

    try:
        program = load_program(str(best_program_path))
    except Exception as e:
        result = _err_payload(
            error_type="ProgramLoadError",
            error_message=f"Failed to import best program: {type(e).__name__}: {e}",
            suggestion="Inspect best/main.py for syntax errors.",
        )
        _write(best_dir, result)
        return result

    if not required_functions_present(program):
        result = _err_payload(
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
        _write(best_dir, result)
        return result

    task_id, task = load_task(data_root, task_file, task_num)
    solutions = load_solutions(data_root, task_file, task_id)

    test_inputs = [np.array(ex["input"]) for ex in task["test"]]
    test_gts = [np.array(gt) for gt in solutions]

    test_attempts: List[List[np.ndarray]] = []
    for inp in test_inputs:
        attempt_1 = program.transform_grid_attempt_1(inp)
        if not isinstance(attempt_1, np.ndarray):
            result = _err_payload(
                error_type="InvalidReturnType",
                error_message="Stage 1: transform_grid_attempt_1 did not return a numpy array.",
                suggestion="Make sure your transform_grid_attempt_1 function returns a 2D numpy array.",
            )
            _write(best_dir, result)
            return result

        attempt_2 = program.transform_grid_attempt_2(inp)
        if not isinstance(attempt_2, np.ndarray):
            result = _err_payload(
                error_type="InvalidReturnType",
                error_message="Stage 1: transform_grid_attempt_2 did not return a numpy array.",
                suggestion="Make sure your transform_grid_attempt_2 function returns a 2D numpy array.",
            )
            _write(best_dir, result)
            return result
        test_attempts.append([attempt_1, attempt_2])

    pass_flags, diag_list = pass_at_2_multi(test_attempts, test_gts)

    metrics: Dict[str, Any] = {
        "runs_successfully": 1.0,
        "combined_score": sum(pass_flags) / len(pass_flags),
        "task_id": task_id,
    }
    artifacts: Dict[str, Any] = {}
    for i, (ex_pass, ex_diag) in enumerate(zip(pass_flags, diag_list)):
        key = f"test_example_{i}"
        metrics[f"{key}_pass_at_2"] = ex_pass
        for attempt_idx, attempt_diag in ex_diag.items():
            metrics[f"{key}_attempt_{attempt_idx}"] = attempt_diag["perfect_match"]
        if ex_pass == 0:
            # OpenEvolve populates artifacts with the LAST failing example's
            # diagnostics (evaluator.py:215 overwrites). We mirror that behavior.
            artifacts = extract_failure_artifacts(ex_diag[0])

    result = {"metrics": metrics, "artifacts": artifacts}
    _write(best_dir, result)
    return result


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _write(best_dir: Path, result: Dict[str, Any]) -> None:
    best_dir.mkdir(parents=True, exist_ok=True)
    out = best_dir / "post_evolution_evaluation_result.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=4, default=_json_default)
    print(f"[post_eval] wrote {out}")
    print(f"[post_eval] metrics: {result.get('metrics', result)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--task_file", default="evaluation")
    ap.add_argument("--task_num", type=int, default=0)
    ap.add_argument(
        "--data_root",
        default="/home/azrsadmin/multiagent/data/arc-prize-2025",
    )
    args = ap.parse_args()
    run_post_eval(args.results_dir, args.task_file, args.task_num, args.data_root)
