import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


# ---------------------------------------------------------------------------
# Core Data Structures: Configuration Space X, Sensor S, Graph G, Problem
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Configuration:
    """6D robot configuration q = (p, v) in X."""
    position: Tuple[float, float, float]
    view: Tuple[float, float, float]

    @property
    def p(self) -> np.ndarray:
        return np.array(self.position, dtype=float)

    @property
    def v(self) -> np.ndarray:
        vec = np.array(self.view, dtype=float)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def euclidean_distance(q1: Configuration, q2: Configuration) -> float:
    """Distance metric l(q1, q2) over position space."""
    return float(np.linalg.norm(q1.p - q2.p))


class ConicSensorModel:
    """Sensor mapping S: X -> 2^I."""
    def __init__(self, fov_half_angle_deg: float = 30.0, max_range: float = np.inf):
        self.fov_half_angle_rad = np.deg2rad(fov_half_angle_deg)
        self.cos_half_fov = np.cos(self.fov_half_angle_rad)
        self.tan_half_fov = np.tan(self.fov_half_angle_rad)
        self.max_range = max_range

    def footprint_radius(self, q: Configuration, z_plane: float = 0.0) -> float:
        """
        Returns the projected circular footprint radius on z = z_plane
        for a nadir-oriented camera at configuration q.
        """
        height = abs(q.p[2] - z_plane)
        if height <= 1e-9 or height > self.max_range:
            return 0.0
        r_fov = height * self.tan_half_fov
        if np.isfinite(self.max_range):
            r_range = np.sqrt(max(self.max_range**2 - height**2, 0.0))
            return float(min(r_fov, r_range))
        return float(r_fov)

    def inspect(self, q: Configuration, pois: np.ndarray) -> Set[int]:
        if len(pois) == 0:
            return set()
        diff = pois - q.p
        dists = np.linalg.norm(diff, axis=1)
        valid_dist = (dists > 1e-9) & (dists <= self.max_range)
        cos_angles = np.zeros(len(pois))
        cos_angles[valid_dist] = (diff[valid_dist] @ q.v) / dists[valid_dist]
        covered = valid_dist & (cos_angles >= self.cos_half_fov)
        return set(np.nonzero(covered)[0].tolist())


@dataclass
class InspectionGraph:
    """Graph G = (V, E) over camera configurations."""
    vertices: List[Configuration]
    edges: Dict[int, Dict[int, float]] = field(default_factory=dict)

    def add_undirected_edge(self, u: int, v: int, cost: float):
        if u == v:
            return
        self.edges.setdefault(u, {})[v] = cost
        self.edges.setdefault(v, {})[u] = cost

    def connect_knn(self, k: int, dist_fn: Callable[[Configuration, Configuration], float]):
        coords = np.array([q.p for q in self.vertices])
        tree = cKDTree(coords)
        _, indices = tree.query(coords, k=min(k + 1, len(self.vertices)))

        self.edges = {i: {} for i in range(len(self.vertices))}
        for u, neighbors in enumerate(indices):
            for v in neighbors:
                if u != v:
                    cost = dist_fn(self.vertices[u], self.vertices[v])
                    self.add_undirected_edge(u, int(v), cost)

    def to_csr_matrix(self) -> csr_matrix:
        """Converts adjacency list to a SciPy CSR matrix for shortest-path queries."""
        n = len(self.vertices)
        rows, cols, data = [], [], []
        for u, nbrs in self.edges.items():
            for v, cost in nbrs.items():
                rows.append(u)
                cols.append(v)
                data.append(cost)
        return csr_matrix((data, (rows, cols)), shape=(n, n))


@dataclass
class InspectionProblem:
    """Full problem tuple (G, I, S, l, q_s)."""
    graph: InspectionGraph
    pois: np.ndarray
    sensor: ConicSensorModel
    dist_fn: Callable[[Configuration, Configuration], float]
    start_idx: int
    coverage_sets: List[Set[int]] = field(init=False)

    def __post_init__(self):
        self.coverage_sets = [
            self.sensor.inspect(q, self.pois) for q in self.graph.vertices
        ]

    @property
    def start_config(self) -> Configuration:
        return self.graph.vertices[self.start_idx]

    def path_length(self, path_indices: List[int]) -> float:
        return sum(
            self.dist_fn(self.graph.vertices[path_indices[i - 1]], self.graph.vertices[path_indices[i]])
            for i in range(1, len(path_indices))
        )

    def path_coverage(self, path_indices: List[int]) -> Set[int]:
        covered = set()
        for idx in path_indices:
            covered |= self.coverage_sets[idx]
        return covered


# ---------------------------------------------------------------------------
# Sampling Methods for POIs (I) and Camera Vertices (V)
# ---------------------------------------------------------------------------

def generate_pois(
    num_pois: int,
    bounds: Tuple[float, float, float, float],
    method: str = "gaussian_clusters",
    z_plane: float = 0.0,
    num_clusters: int = 4,
    cluster_std: float = 3.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = bounds

    if method == "random":
        xs = rng.uniform(xmin, xmax, size=num_pois)
        ys = rng.uniform(ymin, ymax, size=num_pois)
    elif method == "uniform_grid":
        side = int(np.ceil(np.sqrt(num_pois)))
        gx = np.linspace(xmin, xmax, side)
        gy = np.linspace(ymin, ymax, side)
        xx, yy = np.meshgrid(gx, gy)
        xs, ys = xx.ravel(), yy.ravel()
    elif method == "gaussian_clusters":
        margin_x = 0.15 * (xmax - xmin)
        margin_y = 0.15 * (ymax - ymin)
        centers_x = rng.uniform(xmin + margin_x, xmax - margin_x, size=num_clusters)
        centers_y = rng.uniform(ymin + margin_y, ymax - margin_y, size=num_clusters)
        xs, ys = [], []
        per_cluster = np.full(num_clusters, num_pois // num_clusters)
        per_cluster[: num_pois % num_clusters] += 1
        for cx, cy, count in zip(centers_x, centers_y, per_cluster):
            xs.append(np.clip(rng.normal(cx, cluster_std, size=count), xmin, xmax))
            ys.append(np.clip(rng.normal(cy, cluster_std, size=count), ymin, ymax))
        xs, ys = np.concatenate(xs), np.concatenate(ys)
    else:
        raise ValueError(f"Unknown POI sampling method: '{method}'")

    zs = np.full(len(xs), z_plane, dtype=float)
    return np.column_stack((xs, ys, zs))


def generate_camera_vertices(
    num_nodes: int,
    bounds: Tuple[float, float, float, float],
    height: float,
    method: str = "random",
    seed: int = 123,
) -> List[Configuration]:
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = bounds
    nadir = (0.0, 0.0, -1.0)

    if method == "random":
        xs = rng.uniform(xmin, xmax, size=num_nodes)
        ys = rng.uniform(ymin, ymax, size=num_nodes)
    elif method == "uniform_grid":
        side = int(np.ceil(np.sqrt(num_nodes)))
        gx = np.linspace(xmin, xmax, side)
        gy = np.linspace(ymin, ymax, side)
        xx, yy = np.meshgrid(gx, gy)
        xs, ys = xx.ravel(), yy.ravel()
    else:
        raise ValueError(f"Unknown vertex sampling method: '{method}'")

    return [
        Configuration(position=(float(x), float(y), float(height)), view=nadir)
        for x, y in zip(xs, ys)
    ]


# ---------------------------------------------------------------------------
# Visualization & Step-by-Step Animation
# ---------------------------------------------------------------------------

def animate_inspection(
    problem: InspectionProblem,
    full_path: List[int],
    bounds: Tuple[float, float, float, float],
    min_node_size: float = 25.0,
    max_node_size: float = 350.0,
    interval_ms: int = 350,
    save_path: Optional[str] = None,
    fps: Optional[int] = None,
    dpi: int = 150,
    show: bool = True,
):
    """
    Animates the robot moving step-by-step along full_path in G.
    At each step:
      - POIs covered so far turn blue.
      - The robot's projected sensor footprint is drawn on the POI plot.
      - Graph node sizes and colors dynamically shrink/update to reflect their
        remaining marginal coverage |S(q) \ S(P_t)|.
    """
    xmin, xmax, ymin, ymax = bounds
    pad = 0.05 * max(xmax - xmin, ymax - ymin)

    fig, (ax_graph, ax_poi) = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    coords = np.array([q.p for q in problem.graph.vertices])
    z_plane = float(problem.pois[0, 2]) if len(problem.pois) > 0 else 0.0
    init_cov_counts = np.array([len(s) for s in problem.coverage_sets], dtype=float)
    max_init_cov = float(init_cov_counts.max()) if len(init_cov_counts) > 0 else 0.0
    scale_denom = max(max_init_cov, 1.0)

    init_sizes = min_node_size + (init_cov_counts / scale_denom) * (max_node_size - min_node_size)

    # Static edges of G
    drawn = set()
    for u, nbrs in problem.graph.edges.items():
        for v in nbrs:
            edge_key = (min(u, v), max(u, v))
            if edge_key not in drawn:
                drawn.add(edge_key)
                ax_graph.plot(
                    [coords[u, 0], coords[v, 0]],
                    [coords[u, 1], coords[v, 1]],
                    color="gray", alpha=0.3, linewidth=0.8, zorder=1,
                )

    # Dynamic nodes of G
    sc_nodes = ax_graph.scatter(
        coords[:, 0], coords[:, 1],
        s=init_sizes, c=init_cov_counts, cmap="viridis",
        vmin=0.0, vmax=scale_denom,
        edgecolors="black", linewidths=0.6, zorder=2,
    )
    cbar = fig.colorbar(sc_nodes, ax=ax_graph, fraction=0.046, pad=0.04)
    cbar.set_label(r"Remaining marginal coverage $|S(q) \backslash S(P_t)|$")

    start_p = problem.start_config.p
    ax_graph.scatter(
        [start_p[0]], [start_p[1]],
        s=max(init_sizes[problem.start_idx], 120.0),
        facecolors="none", edgecolors="red", linewidths=2.0,
        zorder=3, label=r"Start $q_s$",
    )

    (path_line,) = ax_graph.plot([], [], color="crimson", linewidth=2.2, zorder=4, label="Path $P$")
    robot_dot = ax_graph.scatter([], [], s=160, c="red", marker="^", edgecolors="white", zorder=5, label="Robot")
    ax_graph.legend(loc="upper right")
    ax_graph.set_xlabel("X (m)")
    ax_graph.set_ylabel("Y (m)")

    # Right plot: POIs + projected sensor footprint
    poi_colors = np.full(len(problem.pois), "tab:orange", dtype=object)
    sc_pois = ax_poi.scatter(
        problem.pois[:, 0], problem.pois[:, 1],
        s=22, c=poi_colors, alpha=0.85, edgecolors="none", zorder=2,
    )
    init_radius = problem.sensor.footprint_radius(problem.graph.vertices[full_path[0]], z_plane)
    sensor_footprint = Circle(
        (coords[full_path[0], 0], coords[full_path[0], 1]),
        radius=init_radius,
        facecolor="tab:blue",
        alpha=0.18,
        edgecolor="crimson",
        linestyle="--",
        linewidth=1.5,
        zorder=1,
        label="Sensor FOV",
    )
    ax_poi.add_patch(sensor_footprint)
    robot_proj = ax_poi.scatter([], [], s=100, c="red", marker="x", linewidths=2.0, zorder=3, label="Robot (proj.)")
    ax_poi.legend(loc="upper right")
    ax_poi.set_xlabel("X (m)")

    for ax in (ax_graph, ax_poi):
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.3)

    # Precompute cumulative covered POIs, path lengths, and per-node marginal coverage
    cum_covered: List[Set[int]] = []
    cum_lengths: List[float] = []
    frame_marginal_counts: List[np.ndarray] = []
    running_cov: Set[int] = set()
    running_len = 0.0

    for step, node_idx in enumerate(full_path):
        running_cov = running_cov | problem.coverage_sets[node_idx]
        if step > 0:
            running_len += problem.dist_fn(
                problem.graph.vertices[full_path[step - 1]],
                problem.graph.vertices[node_idx],
            )
        cum_covered.append(set(running_cov))
        cum_lengths.append(running_len)
        marg = np.array(
            [len(s - running_cov) for s in problem.coverage_sets], dtype=float
        )
        frame_marginal_counts.append(marg)

    def update(frame: int):
        sub_path = full_path[: frame + 1]
        px = coords[sub_path, 0]
        py = coords[sub_path, 1]
        curr_idx = full_path[frame]

        path_line.set_data(px, py)
        robot_dot.set_offsets([[px[-1], py[-1]]])
        robot_proj.set_offsets([[px[-1], py[-1]]])

        # Update projected sensor footprint circle on the POI plane
        sensor_footprint.set_center((px[-1], py[-1]))
        sensor_footprint.set_radius(
            problem.sensor.footprint_radius(problem.graph.vertices[curr_idx], z_plane)
        )

        marg_counts = frame_marginal_counts[frame]
        node_sizes = min_node_size + (marg_counts / scale_denom) * (max_node_size - min_node_size)
        sc_nodes.set_sizes(node_sizes)
        sc_nodes.set_array(marg_counts)

        colors = np.full(len(problem.pois), "tab:orange", dtype=object)
        if cum_covered[frame]:
            colors[list(cum_covered[frame])] = "tab:blue"
        sc_pois.set_color(colors)

        ax_graph.set_title(
            rf"Graph $\mathcal{{G}}$ | Step {frame}/{len(full_path)-1} | $\ell(P)$={cum_lengths[frame]:.1f} m"
        )
        ax_poi.set_title(
            rf"POIs $\mathcal{{I}}$ | Covered: {len(cum_covered[frame])}/{len(problem.pois)}"
        )
        return sc_nodes, path_line, robot_dot, robot_proj, sensor_footprint, sc_pois

    anim = FuncAnimation(
        fig, update, frames=len(full_path), interval=interval_ms, repeat=False
    )
    plt.tight_layout()

    if save_path is not None:
        out_fps = fps if fps is not None else max(1, round(1000 / interval_ms))
        anim.save(save_path, writer="ffmpeg", fps=out_fps, dpi=dpi)
        print(f"Saved animation to {save_path} ({out_fps} fps)")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return anim