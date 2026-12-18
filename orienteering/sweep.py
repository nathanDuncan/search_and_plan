import json
import sys
from pathlib import Path
from typing import Dict, List

from main import build_result_filename, run_experiment

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SOLVERS = ["greedy", "ilp"]
ILP_TIME_LIMIT_S = 300.0

# Shared anchor parameters
ANCHOR = {
    "num_nodes": 81,
    "vert_dist": "uniform_grid",
    "num_pois": 400,
    "poi_dist": "gaussian_clusters",
    "budget": 160.0,
}

# Three targeted sweeps matching the evaluation plots
BUDGET_SWEEP = [60.0, 100.0, 140.0, 180.0, 220.0, 260.0]
BUDGET_TRIALS = 5

GRAPH_SIZE_SWEEP = [36, 64, 100, 200, 500, 600, 800, 1000]
GRAPH_SIZE_TRIALS = 5

POI_DIST_SWEEP = ["uniform_grid", "random", "gaussian_clusters"]
DIST_TRIALS = 15


def build_jobs() -> List[Dict]:
    jobs: List[Dict] = []
    seen = set()

    def add_job(solver: str, num_nodes: int, vert_dist: str, num_pois: int, poi_dist: str, budget: float, trial: int):
        key = (solver, num_nodes, vert_dist, num_pois, poi_dist, budget, trial)
        if key not in seen:
            seen.add(key)
            jobs.append(
                {
                    "solver_type": solver,
                    "num_nodes": num_nodes,
                    "vert_dist": vert_dist,
                    "num_pois": num_pois,
                    "poi_dist": poi_dist,
                    "budget": budget,
                    "trial": trial,
                }
            )

    # 1. Coverage vs. Budget
    for b in BUDGET_SWEEP:
        for trial in range(BUDGET_TRIALS):
            for solver in SOLVERS:
                add_job(
                    solver,
                    ANCHOR["num_nodes"],
                    ANCHOR["vert_dist"],
                    ANCHOR["num_pois"],
                    ANCHOR["poi_dist"],
                    b,
                    trial,
                )

    # 2. Computation Time vs. Graph Size
    for n in GRAPH_SIZE_SWEEP:
        for trial in range(GRAPH_SIZE_TRIALS):
            for solver in SOLVERS:
                add_job(
                    solver,
                    n,
                    ANCHOR["vert_dist"],
                    ANCHOR["num_pois"],
                    ANCHOR["poi_dist"],
                    ANCHOR["budget"],
                    trial,
                )

    # 3. Distribution Effects on Coverage
    for poi_dist in POI_DIST_SWEEP:
        for trial in range(DIST_TRIALS):
            for solver in SOLVERS:
                add_job(
                    solver,
                    ANCHOR["num_nodes"],
                    ANCHOR["vert_dist"],
                    ANCHOR["num_pois"],
                    poi_dist,
                    ANCHOR["budget"],
                    trial,
                )

    return jobs


def simple_progress(iterable, total: int):
    """Fallback single-line progress bar if tqdm is not installed."""
    bar_len = 35
    for idx, item in enumerate(iterable, start=1):
        yield item
        filled = int(bar_len * idx / total)
        bar = "#" * filled + "-" * (bar_len - filled)
        sys.stdout.write(f"\rSweep [{bar}] {idx}/{total} ({100.0 * idx / total:5.1f}%)")
        sys.stdout.flush()
    sys.stdout.write("\n")


def _is_valid_result(path: Path) -> bool:
    """Return True if path exists and contains valid JSON with a logged status."""
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and data.get("status") is not None
    except (OSError, json.JSONDecodeError):
        return False


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()

    iterator = (
        tqdm(jobs, desc="Orienteering Sweep", unit="run", ncols=90)
        if tqdm is not None
        else simple_progress(jobs, len(jobs))
    )

    for job in iterator:
        fname = build_result_filename(
            solver=job["solver_type"],
            num_nodes=job["num_nodes"],
            vert_dist=job["vert_dist"],
            num_pois=job["num_pois"],
            poi_dist=job["poi_dist"],
            budget=job["budget"],
            trial=job["trial"],
        )
        if _is_valid_result(OUTPUT_DIR / fname):
            continue

        run_experiment(
            **job,
            time_limit=ILP_TIME_LIMIT_S,
            output_dir=str(OUTPUT_DIR),
            visualize=False,
            save_video_path=None,
            quiet=True,
        )


if __name__ == "__main__":
    main()
