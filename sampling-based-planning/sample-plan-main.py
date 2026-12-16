from RRT import RRTPlanner
from RRTConnect import RRTConnectPlanner
from RRTStar import RRTStarPlanner
from continuous_environments import Environment

import numpy as np
import matplotlib.pyplot as plt

def print_summary_stats(name: str, values: list):
    arr = np.array(values)
    
    val_min = np.min(arr)
    val_max = np.max(arr)
    q1 = np.percentile(arr, 25)
    median = np.median(arr)
    q3 = np.percentile(arr, 75)
    mean = np.mean(arr)
    
    print(f"\n--- {name} ---")
    print(f"  Min:          {val_min:8.2f}")
    print(f"  1st Quartile: {q1:8.2f}")
    print(f"  Median (Q2):  {median:8.2f}")
    print(f"  3rd Quartile: {q3:8.2f}")
    print(f"  Max:          {val_max:8.2f}")
    print(f"  Mean:         {mean:8.2f}")


def collect_study_data(env_setting: str, num_trials: int = 50) -> dict:
    """Runs RRT trials for a given environment and returns collected metrics."""
    env = Environment(env_setting)

    iterations_list = []
    vertices_list = []
    path_length_list = []

    print(f"\nStarting {num_trials} trials on environment '{env_setting}'...")

    for trial in range(1, num_trials + 1):
        planner = RRTPlanner(
            obstacles=env.obstacles,
            min_x=env.min_x,
            max_x=env.max_x,
            min_y=env.min_y,
            max_y=env.max_y,
            eta=2.5,
            eps=0.05,
            show_animation=False
        )

        rx, ry, stats = planner.planning(env.sx, env.sy, env.gx, env.gy)

        iterations_list.append(stats['total_iterations'])
        vertices_list.append(stats['vertices_added'])
        path_length_list.append(stats['path_length'])
        print(f"  [{env_setting} | Trial {trial:02d}/{num_trials}] Finished | "
              f"Iter: {stats['total_iterations']} | Nodes: {stats['vertices_added']} | "
              f"Length: {stats['path_length']:.2f}")

    print(f"\n================ SUMMARY: {env_setting} ================")
    print_summary_stats("Total Iterations", iterations_list)
    print_summary_stats("Vertices Added", vertices_list)
    print_summary_stats("Path Length (m)", path_length_list)

    return {
        'iterations': iterations_list,
        'vertices': vertices_list,
        'path_length': path_length_list
    }


def plot_comparative_histograms(results: dict, num_trials: int, num_bins: int = 60):
    """Plots a 2x3 grid of histograms with shared axes, bin edges, and uniform axis labels."""
    env_names = list(results.keys())
    
    # Define metrics: (dict_key, title, xlabel, color)
    metrics = [
        ('iterations', 'Total Iterations', 'Iterations', 'skyblue'),
        ('vertices', 'Vertices Added to Tree', 'Number of Vertices', 'salmon'),
        # ('path_length', 'Path Length', 'Length (m)', 'mediumseagreen')
    ]

    # Pre-calculate shared bin edges across all environments for each metric
    shared_bins = {}
    for key, _, _, _ in metrics:
        all_values = np.concatenate([results[env][key] for env in env_names])
        shared_bins[key] = np.linspace(np.min(all_values), np.max(all_values), num_bins + 1)

    # Create a 2-row (environments) by 3-column (metrics) subplot grid with shared axes
    fig, axes = plt.subplots(
        nrows=len(env_names), 
        ncols=len(metrics), 
        figsize=(16, 4.5 * len(env_names)), 
        sharex='col',
        sharey='col'
    )

    for row_idx, env_name in enumerate(env_names):
        for col_idx, (key, title, xlabel, color) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            data = results[env_name][key]
            bins = shared_bins[key]

            ax.hist(data, bins=bins, color=color, edgecolor='black', linewidth=0.4, alpha=0.75)

            if row_idx == 0:
                ax.set_title(title, fontsize=12, fontweight='bold')
            
            # Uniform 'Frequency' label and x-axis label on every subplot
            ax.set_ylabel("Frequency")
            ax.set_xlabel(xlabel)
            
            # Show tick numbers on every subplot
            ax.tick_params(axis='x', labelbottom=True)
            ax.tick_params(axis='y', labelleft=True)
            
            ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.suptitle(f"RRT Performance Comparison (N={num_trials} per environment)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
def main():
    print(__file__ + " start!!")
    num_trials = 250

    environments = ['2a', '2b', '2c']

    # 1. Collect data for all environments first
    results = {}
    for env_setting in environments:
        results[env_setting] = collect_study_data(env_setting=env_setting, num_trials=num_trials)

    # 2. Plot with unified x-axis ranges and bin sizes
    plot_comparative_histograms(results, num_trials=num_trials, num_bins=80)
    return

    # Environment selection
    env = Environment('2c')


    # Planner holds search parameters (eta, eps, collision resolution)
    # planner = RRTStarPlanner(
    #     show_animation=True,
    #     obstacles=env.obstacles,
    #     min_x=env.min_x,
    #     max_x=env.max_x,
    #     min_y=env.min_y,
    #     max_y=env.max_y,
    #     eta=2.5,
    #     eps=0.01
    # )

    planner = RRTConnectPlanner(
        show_animation=False,
        obstacles=env.obstacles,
        min_x=env.min_x,
        max_x=env.max_x,
        min_y=env.min_y,
        max_y=env.max_y,
        eta=2.5
    )

    # Execute
    rx, ry, stats = planner.planning(env.sx, env.sy, env.gx, env.gy)

    print("Planning Complete!")
    print(f"  Total Iterations:           {stats['total_iterations']}")
    print(f"  Vertices in Tree:           {stats['vertices_added']}")
    print(f"  Path Length:                {stats['path_length']:.2f} m")


if __name__ == '__main__':
    main()