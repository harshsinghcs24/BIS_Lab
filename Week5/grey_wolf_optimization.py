import numpy as np

# Generator Data: [a, b, c, P_min (MW), P_max (MW)]
GENERATORS = np.array([
    [0.001562, 7.92, 561.0, 100.0, 600.0],  # Generator 1
    [0.001940, 7.85, 310.0, 100.0, 400.0],  # Generator 2
    [0.004820, 7.97,  78.0,  50.0, 200.0]   # Generator 3
])

POWER_DEMAND = 850.0  # Total required power in MW

# Objective Function: Minimize Fuel Cost while meeting Power Demand
def economic_dispatch_cost(power_outputs):
    a = GENERATORS[:, 0]
    b = GENERATORS[:, 1]
    c = GENERATORS[:, 2]

    # Formula 1: Total quadratic fuel cost ($/hr)
    fuel_cost = np.sum(a * (power_outputs ** 2) + b * power_outputs + c)

    # Formula 2: Power balance penalty if total generation != demand
    power_mismatch = abs(np.sum(power_outputs) - POWER_DEMAND)
    penalty = 1000.0 * (power_mismatch ** 2)

    return fuel_cost + penalty

def grey_wolf_optimizer(obj_func, lb, ub, num_wolves, max_iter):
    dim = len(lb)
    alpha_pos, alpha_score = np.zeros(dim), float("inf")
    beta_pos, beta_score = np.zeros(dim), float("inf")
    delta_pos, delta_score = np.zeros(dim), float("inf")

    # Initialize wolf positions within each generator's [P_min, P_max] limits
    positions = np.random.uniform(lb, ub, (num_wolves, dim))

    for iteration in range(max_iter):
        for i in range(num_wolves):
            positions[i] = np.clip(positions[i], lb, ub)
            fitness = obj_func(positions[i])

            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        # Parameter 'a' decreases linearly from 2 to 0
        a = 2 - iteration * (2 / max_iter)

        # Update wolf positions
        for i in range(num_wolves):
            for j in range(dim):
                r1, r2 = np.random.random(), np.random.random()
                A1, C1 = 2 * a * r1 - a, 2 * r2
                X1 = alpha_pos[j] - A1 * abs(C1 * alpha_pos[j] - positions[i][j])

                r1, r2 = np.random.random(), np.random.random()
                A2, C2 = 2 * a * r1 - a, 2 * r2
                X2 = beta_pos[j] - A2 * abs(C2 * beta_pos[j] - positions[i][j])

                r1, r2 = np.random.random(), np.random.random()
                A3, C3 = 2 * a * r1 - a, 2 * r2
                X3 = delta_pos[j] - A3 * abs(C3 * delta_pos[j] - positions[i][j])

                positions[i][j] = (X1 + X2 + X3) / 3.0

    return alpha_pos, alpha_score

if __name__ == "__main__":
    lower_bounds = GENERATORS[:, 3]
    upper_bounds = GENERATORS[:, 4]

    best_power, min_cost = grey_wolf_optimizer(
        obj_func=economic_dispatch_cost,
        lb=lower_bounds,
        ub=upper_bounds,
        num_wolves=40,
        max_iter=300
    )

    print("Optimal Power Allocation (MW):", np.round(best_power, 2))
    print("Total Power Generated (MW):   ", round(np.sum(best_power), 2))
    print("Minimum Fuel Cost ($/hr):     ", round(min_cost, 2))
