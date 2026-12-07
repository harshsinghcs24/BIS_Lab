
import random
import math

random.seed(42)

# Delivery locations
locations = {
    "Warehouse": (0, 0),
    "A": (2, 6),
    "B": (5, 4),
    "C": (6, 1),
    "D": (1, 2),
    "E": (8, 5)
}

cities = list(locations.keys())
n = len(cities)

# Calculate distance between locations
distance = [[0] * n for _ in range(n)]

for i in range(n):
    for j in range(n):
        x1, y1 = locations[cities[i]]
        x2, y2 = locations[cities[j]]
        distance[i][j] = math.sqrt(
            (x2-x1)**2 + (y2-y1)**2
        )

# ACO parameters
ants = 10
iterations = 50
alpha = 1.0
beta = 2.0
rho = 0.5
Q = 100
initial_pheromone = 1.0

# Initialize pheromone trails
pheromone = [
    [initial_pheromone if i != j else 0
     for j in range(n)]
    for i in range(n)
]

best_route = None
best_distance = float('inf')

# ACO algorithm
for iteration in range(iterations):

    all_routes = []

    for ant in range(ants):

        route = [0]
        unvisited = set(range(1, n))

        while unvisited:

            current = route[-1]
            choices = sorted(unvisited)

            probabilities = []

            for city in choices:
                tau = pheromone[current][city] ** alpha
                eta = (1 / distance[current][city]) ** beta
                probabilities.append(tau * eta)

            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            next_city = random.choices(
                choices, weights=probabilities, k=1
            )[0]

            route.append(next_city)
            unvisited.remove(next_city)

        route.append(0)

        total_distance = sum(
            distance[route[i]][route[i+1]]
            for i in range(len(route)-1)
        )

        all_routes.append((route, total_distance))

    # Find shortest route in current iteration
    iteration_best = min(all_routes, key=lambda x: x[1])

    if iteration_best[1] < best_distance:
        best_route = iteration_best[0][:]
        best_distance = iteration_best[1]

    # Evaporate pheromone
    for i in range(n):
        for j in range(n):
            pheromone[i][j] *= (1 - rho)

    # Update pheromone on best route
    route, dist = iteration_best
    deposit = Q / dist

    for i in range(len(route)-1):
        a, b = route[i], route[i+1]
        pheromone[a][b] += deposit
        pheromone[b][a] += deposit

# Display optimal route
print("OPTIMAL DELIVERY ROUTE")
print("----------------------------")

for city in best_route:
    print(cities[city], end=" -> ")

print("\nTotal Distance:",
      round(best_distance, 2), "units")
