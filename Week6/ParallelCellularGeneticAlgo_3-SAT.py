import concurrent.futures
import numpy as np


def evaluate_fitness(assignment, clauses, weights):
    satisfied = 0.0
    for clause, w in zip(clauses, weights):
        clause_sat = False
        for lit in clause:
            var_idx = abs(lit) - 1
            val = assignment[var_idx]
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                clause_sat = True
                break
        if clause_sat:
            satisfied += w
    return satisfied


def count_satisfied_clauses(assignment, clauses):
    return int(evaluate_fitness(assignment, clauses, np.ones(len(clauses))))


def get_von_neumann_neighbors(r, c, rows, cols):
    return [
        (r, c),
        ((r - 1) % rows, c),
        ((r + 1) % rows, c),
        (r, (c - 1) % cols),
        (r, (c + 1) % cols),
    ]


def greedy_local_flip(assignment, clauses, weights):
    best_x = assignment.copy()
    best_fit = evaluate_fitness(best_x, clauses, weights)

    for i in range(len(assignment)):
        candidate = best_x.copy()
        candidate[i] = 1 - candidate[i]
        cand_fit = evaluate_fitness(candidate, clauses, weights)
        if cand_fit > best_fit:
            best_fit = cand_fit
            best_x = candidate

    return best_x, best_fit


def solve_3sat_parallel_cellular(
    clauses,
    num_vars,
    rows=8,
    cols=8,
    max_iters=150,
    workers=4,
    seed=42,
):
    rng = np.random.default_rng(seed)
    num_clauses = len(clauses)

    p_m = 1.0 / num_vars
    weights = np.ones(num_clauses, dtype=float)

    grid = rng.integers(0, 2, size=(rows, cols, num_vars))
    fitness = np.zeros((rows, cols), dtype=float)

    best_assignment = None
    best_raw_satisfied = -1

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:

        tasks = [
            (grid[r, c], clauses, weights)
            for r in range(rows)
            for c in range(cols)
        ]

        results = list(
            executor.map(lambda args: evaluate_fitness(*args), tasks)
        )

        fitness = np.array(results).reshape(rows, cols)

        for iteration in range(1, max_iters + 1):

            for r in range(rows):
                for c in range(cols):
                    raw_sat = count_satisfied_clauses(grid[r, c], clauses)

                    if raw_sat > best_raw_satisfied:
                        best_raw_satisfied = raw_sat
                        best_assignment = grid[r, c].copy()

            if best_raw_satisfied == num_clauses:
                print(f"Exact solution found at iteration {iteration}!")
                break

            def update_cell(pos):
                r, c = pos
                local_rng = np.random.default_rng(
                    seed + iteration * 1000 + r * cols + c
                )

                nbrs = get_von_neumann_neighbors(r, c, rows, cols)
                best_nbr = max(
                    nbrs,
                    key=lambda n: fitness[n[0], n[1]]
                )

                x_curr = grid[r, c]
                x_best = grid[best_nbr[0], best_nbr[1]]

                mask = local_rng.random(num_vars) < 0.5
                offspring = np.where(mask, x_curr, x_best)

                mut_mask = local_rng.random(num_vars) < p_m
                offspring = np.where(
                    mut_mask, 1 - offspring, offspring
                )

                offspring, off_fit = greedy_local_flip(
                    offspring, clauses, weights
                )

                if off_fit >= fitness[r, c]:
                    return offspring, off_fit

                return x_curr, fitness[r, c]

            coords = [
                (r, c)
                for r in range(rows)
                for c in range(cols)
            ]

            updated_cells = list(
                executor.map(update_cell, coords)
            )

            for idx, (r, c) in enumerate(coords):
                grid[r, c], fitness[r, c] = updated_cells[idx]

    for r in range(rows):
        for c in range(cols):
            raw_sat = count_satisfied_clauses(grid[r, c], clauses)

            if raw_sat > best_raw_satisfied:
                best_raw_satisfied = raw_sat
                best_assignment = grid[r, c].copy()

    satisfaction_pct = (best_raw_satisfied / num_clauses) * 100.0

    return best_assignment, best_raw_satisfied, satisfaction_pct


def generate_random_3sat(num_vars=20, num_clauses=85, seed=42):
    rng = np.random.default_rng(seed)
    planted_solution = rng.integers(0, 2, size=num_vars)
    clauses = []

    while len(clauses) < num_clauses:
        vars_chosen = rng.choice(num_vars, size=3, replace=False)
        signs = rng.choice([-1, 1], size=3)

        clause = [
            (int(v) + 1) * int(s)
            for v, s in zip(vars_chosen, signs)
        ]

        if count_satisfied_clauses(planted_solution, [clause]) == 1:
            clauses.append(clause)

    return clauses


if __name__ == "__main__":
    N_VARS = 20
    M_CLAUSES = 85

    cnf_clauses = generate_random_3sat(
        num_vars=N_VARS,
        num_clauses=M_CLAUSES,
        seed=10
    )

    best_x, satisfied_count, ratio = solve_3sat_parallel_cellular(
        clauses=cnf_clauses,
        num_vars=N_VARS,
        rows=8,
        cols=8,
        max_iters=100,
        workers=4,
    )

    print(f"Variables (n):      {N_VARS}")
    print(f"Total Clauses (m):  {M_CLAUSES}")
    print(f"Satisfied Clauses:  {satisfied_count}/{M_CLAUSES} ({ratio:.2f}%)")
    print(f"Best Assignment X*: {best_x.tolist()}")
