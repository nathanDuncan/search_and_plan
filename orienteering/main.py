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


def main():
    # Simulation flags & parameters
    visualize = True
    save_video_path = "inspection.mp4"   # Set to None to skip saving
    bounds = (0.0, 50.0, 0.0, 50.0)
    flight_height = 10.0
    num_pois = 400
    num_nodes = 81          # 9x9 if uniform_grid
    k_neighbors = 6
    fov_half_angle_deg = 30.0
    travel_budget = 160.0   # meters
    planner_mode = "reward"      # "reward" or "reward_vs_cost"

    # 1. Generate POIs I
    pois = generate_pois(
        num_pois=num_pois,
        bounds=bounds,
        method="uniform_grid",
        num_clusters=4,
        cluster_std=4.0,
        seed=42,
    )

    # 2. Generate camera vertices V and connect with k-NN
    vertices = generate_camera_vertices(
        num_nodes=num_nodes,
        bounds=bounds,
        height=flight_height,
        method="uniform_grid",    # try: 'random', 'uniform_grid'
        seed=8,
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

    # 4. Solve with Greedy NBV + Approx-TSP
    # solver = GreedyNBVSolver(problem, mode=planner_mode)
    solver = ILPSolver(problem)
    full_path, selected_nodes, tour_len = solver.solve(budget=travel_budget)
    final_cov = problem.path_coverage(full_path)

    print(f"Planner mode:        {planner_mode}")
    print(f"Selected viewpoints: {len(selected_nodes)} | Expanded path steps: {len(full_path)}")
    print(f"Path length l(P):    {tour_len:.2f} m / {travel_budget:.2f} m budget")
    print(f"POIs covered |S(P)|: {len(final_cov)} / {len(pois)}")
    print(
        f"Wall-clock time:     init={solver.init_time_s*1e3:.2f} ms | "
        f"solve={solver.solve_time_s*1e3:.2f} ms | "
        f"total={solver.total_time_s*1e3:.2f} ms"
    )

    # 5. Animate and/or save MP4
    if visualize or save_video_path is not None:
        animate_inspection(
            problem,
            full_path,
            bounds,
            interval_ms=1000,
            save_path=save_video_path,
            show=visualize,
        )


if __name__ == "__main__":
    main()