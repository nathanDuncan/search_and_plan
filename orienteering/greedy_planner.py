import time
import numpy as np
from typing import Dict, List, Literal, Tuple
from scipy.sparse.csgraph import shortest_path, minimum_spanning_tree

from environment import InspectionProblem


class GreedyNBVSolver:
    """
    Greedy Next-Best-View (NBV) solver with MST-based Approx-TSP routing on G.

    Supports both NBV baselines from Roberts et al. (ICCV 2017):
      - mode="reward":         selects the viewpoint with highest marginal POI gain
                               that still fits within the travel budget.
      - mode="reward_vs_cost": selects the viewpoint maximizing
                               (marginal POI gain / marginal tour cost).
    """
    def __init__(
        self,
        problem: InspectionProblem,
        mode: Literal["reward", "reward_vs_cost"] = "reward_vs_cost",
    ):
        if mode not in ("reward", "reward_vs_cost"):
            raise ValueError(f"Unknown mode '{mode}'. Expected 'reward' or 'reward_vs_cost'.")
        self.problem = problem
        self.mode = mode

        t0 = time.perf_counter()
        csr = problem.graph.to_csr_matrix()
        self.dist_matrix, self.predecessors = shortest_path(
            csr, directed=False, return_predecessors=True
        )
        self.init_time_s: float = time.perf_counter() - t0
        self.solve_time_s: float = 0.0

    @property
    def total_time_s(self) -> float:
        return self.init_time_s + self.solve_time_s

    def _reconstruct_shortest_path(self, u: int, v: int) -> List[int]:
        """Returns the list of graph vertex indices from u to v (inclusive)."""
        if u == v:
            return [u]
        path = [v]
        curr = v
        while curr != u:
            curr = int(self.predecessors[u, curr])
            if curr < 0:
                raise ValueError(f"No path exists between {u} and {v}.")
            path.append(curr)
        path.reverse()
        return path

    def approx_tsp_tour(self, node_subset: List[int]) -> Tuple[List[int], float]:
        """
        2-Approximation TSP (CLRS):
          1. Build MST over node_subset using shortest-path distances in G.
          2. Preorder DFS walk starting from node_subset[0] (start_idx).
          3. Close the loop back to start_idx.
        """
        if len(node_subset) <= 1:
            return list(node_subset), 0.0

        sub_dist = self.dist_matrix[np.ix_(node_subset, node_subset)]
        mst = minimum_spanning_tree(sub_dist).toarray()

        m = len(node_subset)
        adj: Dict[int, List[int]] = {i: [] for i in range(m)}
        for i in range(m):
            for j in range(m):
                if mst[i, j] > 0:
                    adj[i].append(j)
                    adj[j].append(i)

        visited = set()
        order: List[int] = []

        def dfs(u_local: int):
            visited.add(u_local)
            order.append(node_subset[u_local])
            for v_local in adj[u_local]:
                if v_local not in visited:
                    dfs(v_local)

        dfs(0)
        order.append(node_subset[0])

        tour_len = sum(
            self.dist_matrix[order[i - 1], order[i]] for i in range(1, len(order))
        )
        return order, float(tour_len)

    def expand_tour_to_graph_path(self, tour: List[int]) -> List[int]:
        """Expands a high-level TSP tour into a step-by-step walk along edges of G."""
        if len(tour) <= 1:
            return list(tour)
        full_path = [tour[0]]
        for i in range(1, len(tour)):
            segment = self._reconstruct_shortest_path(tour[i - 1], tour[i])
            full_path.extend(segment[1:])
        return full_path

    def solve(self, budget: float) -> Tuple[List[int], List[int], float]:
        """
        Runs the greedy NBV + Approx-TSP loop until the budget is exhausted
        or no more marginal coverage can be gained.

        Returns:
            full_path: step-by-step vertex indices along edges of G
            selected_nodes: high-level viewpoints chosen by NBV
            tour_length: total path length l(P)
        """
        t0 = time.perf_counter()

        start = self.problem.start_idx
        selected = [start]
        covered = set(self.problem.coverage_sets[start])
        current_tour = [start]
        current_len = 0.0

        candidates = {
            i for i in range(len(self.problem.graph.vertices))
            if i != start and np.isfinite(self.dist_matrix[start, i])
        }

        while candidates:
            best_node = None
            best_score = -1.0
            best_tour = None
            best_len = current_len

            for cand in list(candidates):
                marginal_gain = len(self.problem.coverage_sets[cand] - covered)
                if marginal_gain == 0:
                    candidates.remove(cand)
                    continue

                if self.mode == "reward":
                    if marginal_gain <= best_score:
                        continue
                    trial_tour, trial_len = self.approx_tsp_tour(selected + [cand])
                    if trial_len > budget:
                        continue
                    score = float(marginal_gain)
                else:
                    trial_tour, trial_len = self.approx_tsp_tour(selected + [cand])
                    if trial_len > budget:
                        continue
                    marginal_cost = max(trial_len - current_len, 1e-6)
                    score = marginal_gain / marginal_cost

                if score > best_score:
                    best_score = score
                    best_node = cand
                    best_tour = trial_tour
                    best_len = trial_len

            if best_node is None:
                break

            selected.append(best_node)
            candidates.remove(best_node)
            covered |= self.problem.coverage_sets[best_node]
            current_tour = best_tour
            current_len = best_len

        full_path = self.expand_tour_to_graph_path(current_tour)
        self.solve_time_s = time.perf_counter() - t0
        return full_path, selected, current_len