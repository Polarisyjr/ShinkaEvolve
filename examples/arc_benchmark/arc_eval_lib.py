"""Shared ARC-AGI evaluation utilities for evaluate.py (train fitness) and
post_eval.py (held-out test scoring).

Semantics are kept BYTE-FOR-BYTE aligned with OpenEvolve's
examples/arc_benchmark/evaluator.py and post_evolution_eval.py so the two
frameworks produce directly comparable numbers on the same (task, program):

- pass@2 = 1 iff any of the two attempts is a numpy array whose shape matches
  the ground truth AND whose cells all match.
- No truncation of incorrect_indices (OpenEvolve stores the full list).
- No per-attempt exception handling (exceptions propagate so the enclosing
  evaluator can decide whether to abort the whole evaluation, mirroring
  OpenEvolve which has no try/except around attempt calls).
- extract_failure_artifacts returns the same (error_type, error_message,
  suggestion) tuple structure as OpenEvolve's evaluator.py::extract_failure_artifacts.
"""

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def load_program(program_path: str):
    spec = importlib.util.spec_from_file_location("program", program_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def required_functions_present(program) -> bool:
    return hasattr(program, "transform_grid_attempt_1") and hasattr(
        program, "transform_grid_attempt_2"
    )


def pass_at_2_single(
    attempts: List[np.ndarray], gt: np.ndarray
) -> Tuple[int, Dict[int, Dict[str, Any]]]:
    """Identical to OpenEvolve evaluator.py::pass_at_2_accuracy_single."""
    assert len(attempts) == 2, "Expected exactly 2 attempts for pass@2 evaluation."
    diagnostics: Dict[int, Dict[str, Any]] = {}
    passed = False

    for i, pred in enumerate(attempts):
        info: Dict[str, Any] = {}
        if pred.shape != gt.shape:
            info["size_match"] = False
            info["pred_shape"] = pred.shape
            info["gt_shape"] = gt.shape
            info["incorrect_indices"] = None
            attempt_passed = False
        else:
            info["size_match"] = True
            incorrect_mask = pred != gt
            incorrect_indices = np.argwhere(incorrect_mask)
            info["incorrect_indices"] = incorrect_indices.tolist()
            info["num_incorrect"] = int(incorrect_mask.sum())
            attempt_passed = incorrect_mask.sum() == 0
        info["perfect_match"] = attempt_passed
        passed = attempt_passed or passed
        diagnostics[i] = info

    return (1 if passed else 0), diagnostics


def pass_at_2_multi(
    all_attempts: List[List[np.ndarray]], all_gt: List[np.ndarray]
) -> Tuple[List[int], List[Dict[int, Dict[str, Any]]]]:
    assert len(all_attempts) == len(all_gt), "Mismatched number of test cases."
    passes: List[int] = []
    diag_list: List[Dict[int, Dict[str, Any]]] = []
    for attempts, gt in zip(all_attempts, all_gt):
        p, d = pass_at_2_single(attempts, gt)
        passes.append(p)
        diag_list.append(d)
    return passes, diag_list


def extract_failure_artifacts(diagnostics: Dict[str, Any]) -> Dict[str, str]:
    """Identical to OpenEvolve evaluator.py::extract_failure_artifacts."""
    artifacts: Dict[str, str] = {}
    if not diagnostics["size_match"]:
        artifacts["error_type"] = "SizeMismatch"
        artifacts["error_message"] = "Size mismatch found in attempt output."
        artifacts["suggestion"] = "Review your output size determination."
    else:
        artifacts["error_type"] = "IncorrectCells"
        artifacts["error_message"] = (
            f"{diagnostics['num_incorrect']} incorrect cells found at indices "
            f"{diagnostics['incorrect_indices']}."
        )
        artifacts["suggestion"] = "Review your logic to ensure correct cell values."
    return artifacts


def load_task(data_root: str, task_file: str, task_num: int) -> Tuple[str, Dict[str, Any]]:
    path = Path(data_root) / f"arc-agi_{task_file}_challenges.json"
    with open(path) as f:
        tasks = json.load(f)
    task_id = list(tasks.keys())[int(task_num)]
    return task_id, tasks[task_id]


def load_solutions(data_root: str, task_file: str, task_id: str) -> List[List[List[int]]]:
    path = Path(data_root) / f"arc-agi_{task_file}_solutions.json"
    with open(path) as f:
        sols = json.load(f)
    return sols[task_id]
