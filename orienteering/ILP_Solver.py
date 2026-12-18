import cvxpy as cp
import numpy as np
import time


class ILPSolver():
    def __init__(self, problem, time_limit=300.0):
        init_start = time.perf_counter()

        self.problem = problem

        self.N = len(problem.graph.vertices)

        self.arcs = []
        for u in problem.graph.edges:
            for v in problem.graph.edges[u]:
                self.arcs.append((u,v))

        self.M = len(self.arcs)

        self.r = np.zeros(self.M, dtype=float)
        for m, (u, v) in enumerate(self.arcs):
            self.r[m] = problem.graph.edges[u][v]

        # Greedy marginal coverage gains
        self.f = np.zeros(self.N, dtype=float)

        covered = set()
        remaining = set(range(self.N))

        while remaining:
            best_n = None
            best_gain = -1

            for n in remaining:
                marginal_gain = len(problem.coverage_sets[n] - covered)

                if marginal_gain > best_gain:
                    best_gain = marginal_gain
                    best_n = n

            self.f[best_n] = best_gain

            covered |= problem.coverage_sets[best_n]
            remaining.remove(best_n)

        self.A_in = np.zeros((self.N, self.M))
        self.A_out = np.zeros((self.N, self.M))
        for m, (u, v) in enumerate(self.arcs):
            self.A_out[u][m] = 1
            self.A_in[v][m] = 1

        self.T = np.diag(self.r)

        self.R = problem.start_idx
        self.R_prime = [n for n in range(self.N) if n != self.R]

        # Statistics
        self.num_nodes = self.N
        self.num_arcs = self.M
        self.num_selected_nodes = 0
        self.num_active_arcs = 0
        self.status = None
        self.solver_status = None
        self.objective_value = None
        self.mip_gap = None

        self.time_limit = time_limit

        # Timing
        self.init_time_s = time.perf_counter() - init_start
        self.solve_time_s = 0.0
        self.total_time_s = self.init_time_s

    def _resolve_status(self, prob):
        """Returns an accurate solver status string and optional MIP gap."""
        status = prob.status
        mip_gap = None

        extra = getattr(getattr(prob, "solver_stats", None), "extra_stats", None)
        if extra is not None:
            gurobi_status = getattr(extra, "Status", None)
            sol_count = getattr(extra, "SolCount", None)
            raw_gap = getattr(extra, "MIPGap", None)
            if raw_gap is not None and np.isfinite(raw_gap):
                mip_gap = float(raw_gap)

            # Gurobi Status == 9 is GRB.TIME_LIMIT. When no incumbent is found
            # before the time limit, CVXPY reports 'infeasible_inaccurate'.
            if gurobi_status == 9:
                if sol_count == 0:
                    status = "time_limit_no_solution"
                else:
                    status = "user_limit"

        return status, mip_gap

    def solve(self, budget, time_limit=None, quiet=False):

        total_start = time.perf_counter()
        solve_start = time.perf_counter()

        effective_time_limit = self.time_limit if time_limit is None else time_limit
        self.U = np.diag(budget - self.r)

        # Decision variables
        x = cp.Variable(self.M, boolean=True)
        y = cp.Variable(self.N, boolean=True)
        g = cp.Variable(self.M, nonneg=True)

        # Objective
        objective = cp.Maximize(self.f.T @ y)

        # Constraints
        A_out_R = self.A_out[self.R, :]
        A_out_R_prime = self.A_out[self.R_prime, :]
        A_in_R_prime = self.A_in[self.R_prime, :]
        y_R_prime = y[self.R_prime]

        constraints = [
            self.r.T @ x <= budget,                                            # (7b)
            A_out_R @ x >= 1.0,                                                # (7c)
            self.A_out @ x == self.A_in @ x,
            A_out_R_prime @ x >= y_R_prime,
            A_out_R_prime @ g - A_in_R_prime @ g == A_in_R_prime @ self.T @ x,
            g <= self.U @ x,                                                   # (7d)
        ]

        # Solve
        prob = cp.Problem(objective, constraints)
        solve_kwargs = {
            "solver": cp.GUROBI,
            "OutputFlag": 0,
            "verbose": False,
        }
        if effective_time_limit is not None:
            solve_kwargs["TimeLimit"] = effective_time_limit

        prob.solve(**solve_kwargs)

        self.solve_time_s = time.perf_counter() - solve_start

        status, mip_gap = self._resolve_status(prob)
        self.status = status
        self.solver_status = status
        self.mip_gap = mip_gap
        self.objective_value = (
            float(prob.value)
            if prob.value is not None and np.isfinite(prob.value)
            else None
        )

        if not quiet:
            obj_str = f"{self.objective_value:.2f}" if self.objective_value is not None else "None"
            print(f"ILP Status: {self.status}")
            print(f"ILP Objective: {obj_str}")

        # Check whether a solution was found
        if x.value is None or y.value is None:
            self.num_selected_nodes = 0
            self.num_active_arcs = 0
            self.total_time_s = self.init_time_s + (time.perf_counter() - total_start)
            raise ValueError(
                f"The ILP solver did not find a feasible solution (status={self.status})."
            )

        # Extract selected nodes
        selected = [
            n for n in range(self.N)
            if y.value[n] > 0.5
        ]

        self.num_selected_nodes = len(selected)

        # Collect active outbound arcs
        adj = {}

        for m, (u, v) in enumerate(self.arcs):
            if x.value[m] > 0.5:
                adj.setdefault(u, []).append(v)

        self.num_active_arcs = int(np.sum(x.value > 0.5))

        # Trace complete Eulerian tour starting from root (Hierholzer's algorithm)
        stack = [self.R]
        circuit = []
        while stack:
            curr = stack[-1]
            if adj.get(curr):
                stack.append(adj[curr].pop())
            else:
                circuit.append(stack.pop())
        full_path = circuit[::-1]

        # Calculate tour length
        current_len = float(
            self.problem.path_length(full_path)
        )

        # Total execution time (includes initialization + solve + path extraction)
        self.total_time_s = self.init_time_s + (time.perf_counter() - total_start)

        return full_path, selected, current_len