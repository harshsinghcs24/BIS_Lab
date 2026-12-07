import random
import math

TABLE_ROWS = {
    "A": 1000,
    "B": 500,
    "C": 2000,
    "D": 100
}

JOIN_SELECTIVITY = {
    ("A", "B"): 0.02,
    ("B", "C"): 0.01,
    ("C", "D"): 0.03,
    ("A", "C"): 0.05,
    ("B", "D"): 0.04
}

POPULATION_SIZE = 10
CROSSOVER_RATE = 0.80
MUTATION_RATE = 0.20
GENERATIONS = 20

random.seed(42)


def calculate_cost(plan):
    joined = [plan[0]]
    current_rows = TABLE_ROWS[plan[0]]
    total_cost = current_rows

    for table in plan[1:]:
        selectivities = []

        for old_table in joined:
            key = tuple(sorted((old_table, table)))

            if key in JOIN_SELECTIVITY:
                selectivities.append(JOIN_SELECTIVITY[key])

        selectivity = math.prod(selectivities) if selectivities else 1.0

        next_rows = TABLE_ROWS[table]
        result_rows = current_rows * next_rows * selectivity

        total_cost += current_rows + next_rows + result_rows

        current_rows = result_rows
        joined.append(table)

    return total_cost


def fitness(plan):
    return 1000 / max(calculate_cost(plan), 1e-9)


def selection(population):
    candidates = random.sample(population, 3)
    return max(candidates, key=fitness)


def crossover(parent1, parent2):
    n = len(parent1)

    start, end = sorted(random.sample(range(n), 2))

    def create_child(first, second):
        child = [None] * n

        child[start:end + 1] = first[start:end + 1]

        remaining = [x for x in second if x not in child]

        index = 0
        for i in range(n):
            if child[i] is None:
                child[i] = remaining[index]
                index += 1

        return child

    return create_child(parent1, parent2), create_child(parent2, parent1)


def mutation(plan):
    i, j = random.sample(range(len(plan)), 2)

    plan[i], plan[j] = plan[j], plan[i]

    return plan


population = []

for i in range(POPULATION_SIZE):
    plan = list(TABLE_ROWS.keys())
    random.shuffle(plan)
    population.append(plan)


best_plan = min(population, key=calculate_cost)
best_cost = calculate_cost(best_plan)


for generation in range(GENERATIONS):

    new_population = [best_plan[:]]

    while len(new_population) < POPULATION_SIZE:

        parent1 = selection(population)
        parent2 = selection(population)

        if random.random() < CROSSOVER_RATE:
            child1, child2 = crossover(parent1, parent2)
        else:
            child1, child2 = parent1[:], parent2[:]

        for child in (child1, child2):

            if random.random() < MUTATION_RATE:
                mutation(child)

            new_population.append(child)

            if len(new_population) >= POPULATION_SIZE:
                break

    population = new_population

    generation_best = min(population, key=calculate_cost)
    generation_cost = calculate_cost(generation_best)

    if generation_cost < best_cost:
        best_plan = generation_best[:]
        best_cost = generation_cost


print("\nOPTIMAL QUERY EXECUTION PLAN")
print("--------------------------------")

print("Optimal Join Order:", " -> ".join(best_plan))
print("Minimum Execution Cost:", round(best_cost, 2))
print("Fitness Score:", round(fitness(best_plan), 6))
