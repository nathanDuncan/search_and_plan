import cvxpy as cp
import numpy as np
import time


class ILPSolver():
    def __init__(self, problem):
        init_start = time.perf_counter()

        self.problem = problem

        self.N = len(problem.graph.vertices)

        self.arcs = []
        for u in problem.graph.edges:
            for v in problem.graph.edges[u]:
                self.arcs.append((u,v))

        self.M = len(self.arcs)

        self.r = np.zeros(self.M)
        for m, (u,v) in enumerate(self.arcs):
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

        self.A_in  = np.zeros((self.N, self.M))
        self.A_out = np.zeros((self.N, self.M))
        for m, (u,v) in enumerate(self.arcs):
            self.A_out[u][m] = 1
            self.A_in[v][m]  = 1

        self.T = np.diag(self.r)

        self.R = problem.start_idx

        self.R_prime = []
        for n in range(self.N):
            if n != self.R:
                self.R_prime.append(n)

        # Statistics
        self.num_nodes = self.N
        self.num_arcs = self.M
        self.num_selected_nodes = 0
        self.num_active_arcs = 0
        self.objective_value = 0.0
        self.solver_status = None

        # Timing
        self.init_time_s = time.perf_counter() - init_start
        self.solve_time_s = 0.0
        self.total_time_s = 0.0

    def solve(self, budget):

        total_start = time.perf_counter()

        solve_start = time.perf_counter()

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

        constraints = [self.r.T @ x <= budget,            # (7b)
                       A_out_R @ x  >= 1.0,               # (7c)
                       self.A_out @ x == self.A_in @ x,
                       A_out_R_prime @ x >= y_R_prime,
                       A_out_R_prime @ g - A_in_R_prime @ g == A_in_R_prime @ self.T @ x,
                       g <= self.U @ x                    # (7d)
        ]

        # Solve
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.SCIPY)

        self.solve_time_s = time.perf_counter() - solve_start

        self.solver_status = prob.status
        self.objective_value = (
            float(prob.value) if prob.value is not None else 0.0
        )

        print(f"ILP Status: {self.solver_status}")
        print(f"ILP Objective: {self.objective_value:.2f}")

        # Check whether a solution was found
        if x.value is None or y.value is None:
            self.total_time_s = time.perf_counter() - total_start
            raise ValueError("The ILP solver did not find a feasible solution.")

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
                if u not in adj:
                    adj[u] = []
                adj[u].append(v)

        self.num_active_arcs = int(np.sum(x.value > 0.5))

        # Trace full path starting from root
        full_path = [self.R]
        curr = self.R

        while curr in adj and adj[curr]:
            nxt = adj[curr].pop()
            full_path.append(nxt)
            curr = nxt

        # Calculate tour length
        current_len = float(
            self.problem.path_length(full_path)
        )

        # Total execution time
        self.total_time_s = time.perf_counter() - total_start

        return full_path, selected, current_len