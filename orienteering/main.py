import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set, Tuple
from scipy.spatial import cKDTree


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
    """Distance metric l(q1, q2) over position space (\ell)."""
    return float(np.linalg.norm(q1.p - q2.p))


class ConicSensorModel:
    """
    Sensor mapping S: X -> 2^I.
    A POI is covered if it lies within the camera's conic FOV and max range.
    For nadir views at height h, this projects to a circle of radius h * tan(fov_half_angle).
    """
    def __init__(self, fov_half_angle_deg: float = 30.0, max_range: float = np.inf):
        self.cos_half_fov = np.cos(np.deg2rad(fov_half_angle_deg))
        self.max_range = max_range

    def inspect(self, q: Configuration, pois: np.ndarray) -> Set[int]:
        """Returns the set of POI indices covered by configuration q."""
        if len(pois) == 0:
            return set()

        diff = pois - q.p  # (N, 3)
        dists = np.linalg.norm(diff, axis=1)

        # Avoid division by zero if a POI coincides with the camera
        valid_dist = (dists > 1e-9) & (dists <= self.max_range)
        cos_angles = np.zeros(len(pois))
        cos_angles[valid_dist] = (diff[valid_dist] @ q.v) / dists[valid_dist]

        covered = valid_dist & (cos_angles >= self.cos_half_fov)
        return set(np.nonzero(covered)[0].tolist())


@dataclass
class InspectionGraph:
    """Graph G = (V, E) over camera configurations."""
    vertices: List[Configuration]
    edges: Dict[int, Dict[int, float]] = field(default_factory=dict)  # adj list: u -> {v: cost}

    def add_undirected_edge(self, u: int, v: int, cost: float):
        if u == v:
            return
        self.edges.setdefault(u, {})[v] = cost
        self.edges.setdefault(v, {})[u] = cost

    def connect_knn(self, k: int, dist_fn: Callable[[Configuration, Configuration], float]):
        """Connects each vertex to its k nearest neighbors (symmetrized to undirected)."""
        coords = np.array([q.p for q in self.vertices])
        tree = cKDTree(coords)
        # k + 1 because the query point itself is returned at distance 0
        _, indices = tree.query(coords, k=min(k + 1, len(self.vertices)))

        self.edges = {i: {} for i in range(len(self.vertices))}
        for u, neighbors in enumerate(indices):
            for v in neighbors:
                if u != v:
                    cost = dist_fn(self.vertices[u], self.vertices[v])
                    self.add_undirected_edge(u, int(v), cost)


@dataclass
class InspectionProblem:
    """Full problem tuple (G, I, S, l, q_s)."""
    graph: InspectionGraph
    pois: np.ndarray  # (K, 3)
    sensor: ConicSensorModel
    dist_fn: Callable[[Configuration, Configuration], float]
    start_idx: int
    coverage_sets: List[Set[int]] = field(init=False)

    def __post_init__(self):
        # Precompute S(q) for every vertex q in G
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
    """
    Generate a set of POIs I on a 2D plane at z = z_plane.
    Supported methods: 'uniform_grid', 'random', 'gaussian_clusters'.
    """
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
        xs = xx.ravel()[:num_pois]
        ys = yy.ravel()[:num_pois]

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
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)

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
    """
    Generate nadir camera configurations on the plane z = height.
    Supported methods: 'random', 'uniform_grid'.
    """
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
        xs = xx.ravel()[:num_nodes]
        ys = yy.ravel()[:num_nodes]
    else:
        raise ValueError(f"Unknown vertex sampling method: '{method}'")

    return [
        Configuration(position=(float(x), float(y), float(height)), view=nadir)
        for x, y in zip(xs, ys)
    ]


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_inspection_environment(
    problem: InspectionProblem,
    bounds: Tuple[float, float, float, float],
    min_node_size: float = 25.0,
    max_node_size: float = 350.0,
):
    """
    Plots two side-by-side equal-scale figures:
      Left:  Inspection Graph G with nodes dilated by |S(q)|.
      Right: Point of Interest distribution I.
    """
    xmin, xmax, ymin, ymax = bounds
    pad = 0.05 * max(xmax - xmin, ymax - ymin)

    fig, (ax_graph, ax_poi) = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    # --- Compute normalized node sizes from |S(q)| ---
    cov_counts = np.array([len(s) for s in problem.coverage_sets], dtype=float)
    max_cov = cov_counts.max() if len(cov_counts) > 0 else 0.0

    if max_cov > 0:
        norm_cov = cov_counts / max_cov
    else:
        norm_cov = np.zeros_like(cov_counts)

    node_sizes = min_node_size + norm_cov * (max_node_size - min_node_size)

    # --- Left Plot: Graph G ---
    coords = np.array([q.p for q in problem.graph.vertices])

    # Draw undirected edges once
    drawn = set()
    for u, nbrs in problem.graph.edges.items():
        for v in nbrs:
            edge_key = (min(u, v), max(u, v))
            if edge_key not in drawn:
                drawn.add(edge_key)
                ax_graph.plot(
                    [coords[u, 0], coords[v, 0]],
                    [coords[u, 1], coords[v, 1]],
                    color="gray",
                    alpha=0.35,
                    linewidth=0.8,
                    zorder=1,
                )

    sc = ax_graph.scatter(
        coords[:, 0],
        coords[:, 1],
        s=node_sizes,
        c=cov_counts,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.6,
        zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax_graph, fraction=0.046, pad=0.04)
    cbar.set_label("|S(q)| (POIs covered)")

    # Highlight start configuration q_s
    start_p = problem.start_config.p
    ax_graph.scatter(
        [start_p[0]],
        [start_p[1]],
        s=max(node_sizes[problem.start_idx], 120.0),
        facecolors="none",
        edgecolors="red",
        linewidths=2.2,
        zorder=3,
        label=r"Start $q_s$",
    )
    ax_graph.legend(loc="upper right")
    ax_graph.set_title(
        rf"Inspection Graph $\mathcal{{G}}$ (N={len(coords)}, max $|S(q)|$={int(max_cov)})"
    )
    ax_graph.set_xlabel("X (m)")
    ax_graph.set_ylabel("Y (m)")

    # --- Right Plot: POI Distribution I ---
    ax_poi.scatter(
        problem.pois[:, 0],
        problem.pois[:, 1],
        s=18,
        c="tab:orange",
        alpha=0.8,
        edgecolors="none",
    )
    ax_poi.set_title(rf"Points of Interest $\mathcal{{I}}$ (K={len(problem.pois)})")
    ax_poi.set_xlabel("X (m)")

    # Enforce identical equal scales on both plots
    for ax in (ax_graph, ax_poi):
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main 
# ---------------------------------------------------------------------------

def main():
    # Workspace & sampling parameters
    bounds = (0.0, 50.0, 0.0, 50.0)  # (xmin, xmax, ymin, ymax) in meters
    flight_height = 10.0             # z = h for camera plane
    num_pois = 400
    num_nodes = 80
    k_neighbors = 4
    fov_half_angle_deg = 30.0        # footprint radius = 10 * tan(30 deg) ~= 5.77 m

    # 1. Generate POIs I on z = 0
    pois = generate_pois(
        num_pois=num_pois,
        bounds=bounds,
        method="gaussian_clusters",  #'uniform_grid', 'random', 'gaussian_clusters'
        num_clusters=4,
        cluster_std=4.0,
        seed=42,
    )

    # 2. Generate camera vertices V on z = h and connect with k-NN
    vertices = generate_camera_vertices(
        num_nodes=num_nodes,
        bounds=bounds,
        height=flight_height,
        method="uniform_grid",             #'random', 'uniform_grid'
        seed=7,
    )
    graph = InspectionGraph(vertices=vertices)
    graph.connect_knn(k=k_neighbors, dist_fn=euclidean_distance)

    # 3. Build sensor model S and assemble problem tuple (G, I, S, l, q_s)
    sensor = ConicSensorModel(fov_half_angle_deg=fov_half_angle_deg)
    problem = InspectionProblem(
        graph=graph,
        pois=pois,
        sensor=sensor,
        dist_fn=euclidean_distance,
        start_idx=0,
    )

    # 4. Print quick environment summary
    total_possible = len(problem.path_coverage(list(range(len(vertices)))))
    print(f"Graph: {len(vertices)} nodes, {sum(len(e) for e in graph.edges.values()) // 2} undirected edges")
    print(f"POIs:  {len(pois)} total, {total_possible} coverable by at least one node in G")

    # 5. Visualize
    plot_inspection_environment(problem, bounds, min_node_size=25.0, max_node_size=350.0)


if __name__ == "__main__":
    main()