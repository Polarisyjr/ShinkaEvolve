#!/usr/bin/env python3
"""Driver for ARC-AGI single-task evolution on ShinkaEvolve.

Per-task system_message injection mirrors OpenEvolve's examples/arc_benchmark/
generate_config.py so both frameworks see the same task information.

Usage:
    python run_evo.py --config_path ../../vllm_4agent.yaml --task_num 0
"""

import argparse
import yaml

from shinka.core import ShinkaEvolveRunner, EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig

from arc_eval_lib import load_task


def build_task_sys_msg(task_file: str, task_num: int, data_root: str) -> str:
    """Identical wording and formatting to OpenEvolve's
    examples/arc_benchmark/generate_config.py::load_task_as_prompt so the two
    frameworks receive the same system message for the same (task_file, task_num).
    """
    _, task = load_task(data_root, task_file, task_num)

    train_inputs = [ex["input"] for ex in task["train"]]
    train_outputs = [ex["output"] for ex in task["train"]]
    test_inputs = [ex["input"] for ex in task["test"]]

    train_pairs = ""
    for i, (inp, out) in enumerate(zip(train_inputs, train_outputs)):
        train_pairs += f"In {i} - {inp}\nOut {i} - {out}\n"

    test_input = ""
    for i, inp in enumerate(test_inputs):
        test_input += f"In Test {i} - {inp}\n"

    return f"""You are participating in a puzzle solving competition. You are an expert at solving puzzles.
Find the common pattern that transforms each input grid into its corresponding output grid...

Your task is to write a python function that transforms each input grid into its corresponding output grid. This function must:
- Apply consistently to ALL training examples
- Be general enough to work on new test cases
- Be intuitive and easy to understand
- Apply the pattern without referencing specific example numbers

You are provided the following training example grids:
{train_pairs}

You are also provided the test input that you have to succesfully transform into the output using your python code:
{test_input}

Looking carefully at the train input-output pairs, understand the transformation and modify PYTHON functions to generate 2 attempts to solve the task. These python functions will sequentially take each input grid as a numpy array and output the transformed grid as a numpy array. Your solution will then be evaluated against the ground truth output grid.
Remember to only output the modified python functions as your solution."""


def main(
    config_path: str,
    task_num: int,
    task_file: str,
    data_root: str,
    num_generations: int | None = None,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    sys_msg = build_task_sys_msg(task_file, task_num, data_root)

    results_dir = f"results/arc_{task_file}_task_{task_num}"
    config["evo_config"]["task_sys_msg"] = sys_msg
    config["evo_config"]["results_dir"] = results_dir
    config["evo_config"]["use_text_feedback"] = True
    if num_generations is not None:
        config["evo_config"]["num_generations"] = num_generations

    evo_config = EvolutionConfig(**config["evo_config"])
    job_config = LocalJobConfig(
        eval_program_path="evaluate.py",
        time="00:10:00",
        conda_env="shinka",
        extra_cmd_args={
            "task_file": task_file,
            "task_num": task_num,
            "data_root": data_root,
        },
    )
    db_config = DatabaseConfig(**config["db_config"])

    runner = ShinkaEvolveRunner(
        evo_config=evo_config,
        job_config=job_config,
        db_config=db_config,
        max_evaluation_jobs=config.get("max_evaluation_jobs"),
        max_proposal_jobs=config.get("max_proposal_jobs"),
        max_db_workers=config.get("max_db_workers"),
        debug=False,
        verbose=True,
    )
    runner.run()

    # Post-evolution held-out test eval on {results_dir}/best/main.py
    from post_eval import run_post_eval

    run_post_eval(
        results_dir=results_dir,
        task_file=task_file,
        task_num=task_num,
        data_root=data_root,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", default="../../vllm_4agent.yaml")
    ap.add_argument("--task_num", type=int, default=0)
    ap.add_argument("--task_file", default="evaluation", choices=["training", "evaluation"])
    ap.add_argument(
        "--data_root",
        default="/home/azrsadmin/multiagent/data/arc-prize-2024",
    )
    ap.add_argument(
        "--num_generations",
        type=int,
        default=None,
        help="Override num_generations from yaml (useful for short tests).",
    )
    args = ap.parse_args()
    main(args.config_path, args.task_num, args.task_file, args.data_root, args.num_generations)
