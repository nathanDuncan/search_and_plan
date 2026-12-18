import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

from environment import (
    ConicSensorModel,
    InspectionGraph,
    InspectionProblem,
    animate_inspection,
    euclidean_distance,
    generate_camera_vertices,
    generate_pois,
)
from greedy_planner import GreedyNBVSolver
from ILP_Solver import ILPSolver


DIST_LABELS = {
    "uniform_grid": "Uniform",
    "random": "Random",
    "gaussian_clusters": "Cluster",
}

SOLVER_LABELS = {
    "greedy": "Greedy",
    "ilp": "ILP",
}


def build_result_filename(
    solver: str,
    num_nodes: int,
    vert_dist: str,
    num_pois: int,
    poi_dist: str,
    budget: float,
    trial: int,
) -> str:
    b_str = f"{int(budget)}" if float(budget).is_integer() else f"{budget:.1f}"
    return (
        f"{SOLVER_LABELS[solver]}"
        f"-Vert-{num_nodes}-{DIST_LABELS[vert_dist]}"
        f"-POI-{num_pois}-{DIST_LABELS[poi_dist]}"
        f"-B-{b_str}"
        f"-Trial-{trial:03d}.json"
    )


def run_experiment(
    solver_type: str = "greedy",
    num_nodes: int = 81,
    vert_dist: str = "uniform_grid",
    num_pois: int = 400,
    poi_dist: str = "uniform_grid",
    budget: float = 160.0,
    trial: int = 0,
    k_neighbors: int = 6,
    flight_height: float = 10.0,
    fov_half_angle_deg: float = 30.0,
    bounds: tuple = (0.0, 50.0, 0.0, 50.0),
    num_clusters: int = 4,
    cluster_std: float = 4.0,
    time_limit: float = 300.0,
    output_dir: str = "results",
    visualize: bool = False,
    save_video_path: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    # Paired deterministic seeds per trial so both solvers see the exact same environment
    poi_seed = 1000 + trial
    vert_seed = 2000 + trial

    # Generate POIs I
    pois = generate_pois(
        num_pois=num_pois,
        bounds=bounds,
        method=poi_dist,
        num_clusters=num_clusters,
        cluster_std=cluster_std,
        seed=poi_seed,
    )

    # Generate camera vertices V and connect with k-NN
    vertices = generate_camera_vertices(
        num_nodes=num_nodes,
        bounds=bounds,
        height=flight_height,
        method=vert_dist,
        seed=vert_seed,
    )
    graph = InspectionGraph(vertices=vertices)
    graph.connect_knn(k=k_neighbors, dist_fn=euclidean_distance)

    # 3. Assemble problem tuple (G, I, S, l, q_s)
    sensor = ConicSensorModel(fov_half_angle_deg=fov_half_angle_deg)
    problem = InspectionProblem(
        graph=graph,
        pois=pois,
        sensor=sensor,
        dist_fn=euclidean_distance,
        start_idx=0,
    )

    # 4. Solve
    if solver_type == "greedy":
        solver = GreedyNBVSolver(problem, mode="reward")
        full_path, selected_nodes, tour_len = solver.solve(budget=budget)
        status = "optimal"
        ilp_objective = None
        mip_gap = None
    elif solver_type == "ilp":
        solver = ILPSolver(problem, time_limit=time_limit)
        try:
            full_path, selected_nodes, tour_len = solver.solve(
                budget=budget, quiet=quiet
            )
        except ValueError:
            full_path, selected_nodes, tour_len = [], [], 0.0
        status = getattr(solver, "status", None) or getattr(solver, "solver_status", "unknown")
        ilp_objective = getattr(solver, "objective_value", None)
        mip_gap = getattr(solver, "mip_gap", None)
    else:
        raise ValueError(f"Unknown solver_type: '{solver_type}'")

    final_cov = problem.path_coverage(full_path)
    actual_pois = len(pois)
    actual_nodes = len(vertices)
    cov_count = len(final_cov)
    cov_pct = (100.0 * cov_count / actual_pois) if actual_pois > 0 else 0.0

    result = {
        "solver": solver_type,
        "solver_label": SOLVER_LABELS[solver_type],
        "trial": trial,
        "poi_seed": poi_seed,
        "vert_seed": vert_seed,
        "num_nodes_requested": num_nodes,
        "num_nodes_actual": actual_nodes,
        "vert_dist": vert_dist,
        "num_pois_requested": num_pois,
        "num_pois_actual": actual_pois,
        "poi_dist": poi_dist,
        "k_neighbors": k_neighbors,
        "budget": budget,
        "time_limit_s": time_limit if solver_type == "ilp" else None,
        "status": status,
        "ilp_objective": ilp_objective,
        "mip_gap": mip_gap,
        "selected_viewpoints": len(selected_nodes),
        "expanded_path_steps": len(full_path),
        "path_length_m": float(tour_len),
        "budget_utilization_pct": (100.0 * tour_len / budget) if budget > 0 else 0.0,
        "pois_covered": cov_count,
        "coverage_pct": cov_pct,
        "init_time_s": float(getattr(solver, "init_time_s", 0.0)),
        "solve_time_s": float(getattr(solver, "solve_time_s", 0.0)),
        "total_time_s": float(getattr(solver, "total_time_s", 0.0)),
    }

    # 5. Save JSON
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = build_result_filename(
        solver=solver_type,
        num_nodes=num_nodes,
        vert_dist=vert_dist,
        num_pois=num_pois,
        poi_dist=poi_dist,
        budget=budget,
        trial=trial,
    )
    out_path = out_dir / fname
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    tmp_path.replace(out_path)

    if not quiet:
        print(f"Saved: {out_path}")
        print(
            f"Solver: {solver_type} | Status: {status} | "
            f"Covered: {cov_count}/{actual_pois} ({cov_pct:.1f}%) | "
            f"Length: {tour_len:.2f}/{budget:.2f} m | "
            f"Total time: {result['total_time_s']:.3f} s"
        )

    if (visualize or save_video_path is not None) and len(full_path) > 0:
        animate_inspection(
            problem,
            full_path,
            bounds,
            interval_ms=1000,
            save_path=save_video_path,
            show=visualize,
        )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single orienteering experiment.")
    parser.add_argument("--solver", choices=["greedy", "ilp"], default="ilp")
    parser.add_argument("--num-nodes", type=int, default=81)
    parser.add_argument(
        "--vert-dist",
        choices=["uniform_grid", "random"],
        default="uniform_grid",
    )
    parser.add_argument("--num-pois", type=int, default=400)
    parser.add_argument(
        "--poi-dist",
        choices=["uniform_grid", "random", "gaussian_clusters"],
        default="uniform_grid",
    )
    parser.add_argument("--budget", type=float, default=160.0)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--k-neighbors", type=int, default=6)
    parser.add_argument("--flight-height", type=float, default=10.0)
    parser.add_argument("--fov", type=float, default=30.0)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--save-video", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        solver_type=args.solver,
        num_nodes=args.num_nodes,
        vert_dist=args.vert_dist,
        num_pois=args.num_pois,
        poi_dist=args.poi_dist,
        budget=args.budget,
        trial=args.trial,
        k_neighbors=args.k_neighbors,
        flight_height=args.flight_height,
        fov_half_angle_deg=args.fov,
        time_limit=args.time_limit,
        output_dir=args.output_dir,
        visualize=args.visualize,
        save_video_path=args.save_video,
        quiet=args.quiet,
    )
