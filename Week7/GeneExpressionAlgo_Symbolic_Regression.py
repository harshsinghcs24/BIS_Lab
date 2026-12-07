from collections import deque
import numpy as np


FUNCTIONS = {
    "+": (2, lambda a, b: a + b),
    "-": (2, lambda a, b: a - b),
    "*": (2, lambda a, b: a * b),
    "/": (2, lambda a, b: np.where(np.abs(b) > 1e-6, a / b, 1.0)),
}
TERMINALS = ["x", "1.0", "2.0"]
MAX_ARITY = 2


class Node:
    def __init__(self, symbol):
        self.symbol = symbol
        self.children = []


def express_gene(gene):
    root = Node(gene[0])
    queue = deque([root])
    idx = 1

    while queue and idx < len(gene):
        current = queue.popleft()
        if current.symbol in FUNCTIONS:
            arity, _ = FUNCTIONS[current.symbol]
            for _ in range(arity):
                if idx < len(gene):
                    child = Node(gene[idx])
                    current.children.append(child)
                    queue.append(child)
                    idx += 1
    return root


def evaluate_tree(node, x_vals):
    if node.symbol in FUNCTIONS:
        _, func = FUNCTIONS[node.symbol]
        args = [evaluate_tree(child, x_vals) for child in node.children]
        return func(*args)
    if node.symbol == "x":
        return x_vals
    return np.full_like(x_vals, float(node.symbol), dtype=float)


def tree_to_formula(node):
    if node.symbol in FUNCTIONS:
        left = tree_to_formula(node.children[0])
        right = tree_to_formula(node.children[1])
        return f"({left} {node.symbol} {right})"
    return node.symbol


def express_chromosome(chromosome):
    return [express_gene(gene) for gene in chromosome]


def predict(chromosome, x_vals):
    trees = express_chromosome(chromosome)
    total = np.zeros_like(x_vals, dtype=float)
    for t in trees:
        total += evaluate_tree(t, x_vals)
    return total


def chromosome_to_formula(chromosome):
    trees = express_chromosome(chromosome)
    return " + ".join(tree_to_formula(t) for t in trees)


def evaluate_fitness(chromosome, x_data, y_data):
    y_pred = predict(chromosome, x_data)
    rmse = float(np.sqrt(np.mean((y_pred - y_data) ** 2)))
    if np.isnan(rmse) or np.isinf(rmse):
        return 0.0, np.inf
    fitness = 1000.0 / (1.0 + rmse)
    return fitness, rmse


def random_gene(rng, head_len, tail_len):
    head_symbols = list(FUNCTIONS.keys()) + TERMINALS
    head = list(rng.choice(head_symbols, size=head_len))
    tail = list(rng.choice(TERMINALS, size=tail_len))
    return head + tail


def run_gea_symbolic_regression(
    x_data,
    y_data,
    pop_size=100,
    num_genes=2,
    head_len=4,
    crossover_rate=0.7,
    mutation_rate=0.05,
    max_generations=150,
    seed=42,
):
    rng = np.random.default_rng(seed)

    tail_len = head_len * (MAX_ARITY - 1) + 1
    gene_len = head_len + tail_len
    head_symbols = list(FUNCTIONS.keys()) + TERMINALS

    population = [
        [random_gene(rng, head_len, tail_len) for _ in range(num_genes)]
        for _ in range(pop_size)
    ]

    best_chromosome = None
    best_fitness = -1.0
    best_rmse = np.inf

    for gen in range(1, max_generations + 1):
        scored = [evaluate_fitness(ind, x_data, y_data) for ind in population]
        fitnesses = np.array([s[0] for s in scored])
        rmses = np.array([s[1] for s in scored])

        gen_best_idx = int(np.argmax(fitnesses))
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = float(fitnesses[gen_best_idx])
            best_rmse = float(rmses[gen_best_idx])
            best_chromosome = [g.copy() for g in population[gen_best_idx]]

        if best_rmse <= 1e-4:
            print(f"Exact formula discovered at generation {gen}!")
            break

        next_population = [[g.copy() for g in best_chromosome]]
        total_fit = np.sum(fitnesses)
        probs = (
            fitnesses / total_fit
            if total_fit > 0
            else np.ones(pop_size) / pop_size
        )

        while len(next_population) < pop_size:
            p1_idx, p2_idx = rng.choice(pop_size, size=2, p=probs)
            child1 = [g.copy() for g in population[p1_idx]]
            child2 = [g.copy() for g in population[p2_idx]]

            if rng.random() < crossover_rate:
                flat1 = [sym for g in child1 for sym in g]
                flat2 = [sym for g in child2 for sym in g]
                pt = int(rng.integers(1, len(flat1)))
                new_flat1 = flat1[:pt] + flat2[pt:]
                new_flat2 = flat2[:pt] + flat1[pt:]
                child1 = [
                    new_flat1[i * gene_len : (i + 1) * gene_len]
                    for i in range(num_genes)
                ]
                child2 = [
                    new_flat2[i * gene_len : (i + 1) * gene_len]
                    for i in range(num_genes)
                ]

            for child in (child1, child2):
                for g in range(num_genes):
                    for pos in range(gene_len):
                        if rng.random() < mutation_rate:
                            if pos < head_len:
                                child[g][pos] = str(rng.choice(head_symbols))
                            else:
                                child[g][pos] = str(rng.choice(TERMINALS))

            next_population.append(child1)
            if len(next_population) < pop_size:
                next_population.append(child2)

        population = next_population

    return best_chromosome, best_fitness, best_rmse


if __name__ == "__main__":
    x_train = np.linspace(-5, 5, 40)
    y_train = x_train**2 + 2 * x_train + 1

    best_chrom, best_fit, final_rmse = run_gea_symbolic_regression(
        x_data=x_train,
        y_data=y_train,
        pop_size=120,
        num_genes=2,
        head_len=4,
        crossover_rate=0.75,
        mutation_rate=0.06,
        max_generations=150,
    )

    print("Target Equation:     x^2 + 2x + 1")
    print(f"Discovered Formula:  {chromosome_to_formula(best_chrom)}")
    print(f"Best Fitness:        {best_fit:.4f} / 1000.0")
    print(f"Final RMSE:          {final_rmse:.6f}")
