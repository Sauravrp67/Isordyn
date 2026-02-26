"""Collect one named experiment into temp/<experiment>/cases."""

import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
asset_parser = argparse.ArgumentParser(add_help=False)
asset_parser.add_argument("--assets", type=Path, default=ROOT / "models")
asset_args, _ = asset_parser.parse_known_args()
os.environ["LIBERO_CONFIG_PATH"] = str(asset_args.assets.resolve() / "libero")
sys.path.insert(0, str(ROOT / "src"))

from libero_runtime import activate_libero
from common import (
    case_id,
    bind_dependencies,
    in_workspace,
    names,
)
from collection import numerical_case, collect_trajectory_case
from numerical_paths import collect_flow_case
from physical import collect_case as collect_physical_case
from closed_loop import collect_case as collect_closed_loop_case
from rk2_sweep import collect_offline, collect_control
from component_intervention import collect_case as collect_component_case
from endpoint_sensitivity import collect_case as collect_endpoint_case
from stage_input_intervention import collect_stage_input_case
from independent_validation import collect_replication_case
from policy import SmolVLAAdapter, configure_reproducibility

def collector(study):
    return {
        "numerical_reference": numerical_case,
        "numerical_flow": collect_flow_case,
        "numerical_trajectory": collect_trajectory_case,
        "physical_branching": collect_physical_case,
        "closed_loop_success": collect_closed_loop_case,
        "rk2_offline": collect_offline,
        "rk2_control": collect_control,
        "component_factorial": collect_component_case,
        "endpoint_sensitivity": collect_endpoint_case,
        "endpoint_control": collect_stage_input_case,
        "independent_validation": collect_replication_case,
    }[study]


def collect(name, scope, workspace, assets, resume=False, output_root="temp"):
    for key, value in {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
    }.items():
        os.environ.setdefault(key, value)

    output_root = Path(output_root).resolve()
    run_path = output_root / name
    case_root = run_path / "cases"
    with in_workspace(workspace):
        cfg = bind_dependencies(name, scope, output_root)
        for case in cfg["cases"]:
            if "observation" in case and not Path(case["observation"]).is_file():
                raise FileNotFoundError(
                    f"Prepare the selected observations first: {case['observation']}"
                )
        if case_root.exists() and any(case_root.glob("*/record.json")) and not resume:
            raise FileExistsError(f"Cases already exist in {case_root}; use --resume")
        case_root.mkdir(parents=True, exist_ok=True)
        keys = [case_id(case) for case in cfg["cases"]]
        if len(set(keys)) != len(keys):
            raise ValueError("Experiment cases do not have unique readable names")
        if cfg["study"] in {
            "physical_branching", "closed_loop_success", "rk2_control",
            "component_factorial", "endpoint_control", "independent_validation",
        }:
            activate_libero(Path(assets).resolve() / "libero")
        configure_reproducibility(cfg["seed"])
        adapter = SmolVLAAdapter(
            str(Path(assets).resolve() / "policy"),
            str(Path(assets).resolve() / "vlm"), precision="fp32",
        )
        collect_case = collector(cfg["study"])
        for index, case in enumerate(cfg["cases"], 1):
            directory = case_root / case_id(case)
            if (directory / "record.json").is_file():
                if resume:
                    continue
                raise FileExistsError(f"Completed case already exists: {directory}")
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True)
            print(f"{name}: {index}/{len(keys)} {case_id(case)}", flush=True)
            collect_case(adapter, cfg, case, directory)
    return {"experiment": name, "cases": len(keys), "directory": str(run_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=names())
    parser.add_argument(
        "--scope",
        choices=("paper", "check"),
        default="paper",
        help="Collect the full frozen case set or its fixed implementation sample",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "temp")
    parser.add_argument("--assets", type=Path, default=ROOT / "models")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config_name = args.experiment
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    result = collect(
        config_name,
        args.scope,
        ROOT,
        args.assets,
        resume=args.resume,
        output_root=args.output,
    )
    print(f"Collected {result['cases']} cases in {args.output / args.experiment}")


if __name__ == "__main__":
    main()
