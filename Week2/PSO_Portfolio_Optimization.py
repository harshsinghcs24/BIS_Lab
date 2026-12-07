
import random
import math

random.seed(42)

# Portfolio data
stocks = ["A", "B", "C", "D"]

returns = [0.12, 0.10, 0.15, 0.08]

covariance = [
    [0.04, 0.009, 0.015, 0.006],
    [0.009, 0.0225, 0.01125, 0.0045],
    [0.015, 0.01125, 0.0625, 0.0075],
    [0.006, 0.0045, 0.0075, 0.01]
]

risk_free = 0.04

# PSO parameters
particles = 20
iterations = 40
w = 0.6
c1 = 1.5
c2 = 1.5
n = len(stocks)


def normalize(position):
    total = sum(max(0, x) for x in position)

    if total == 0:
        return [1/n] * n

    return [max(0, x)/total for x in position]


def fitness(position):
    ret = sum(position[i] * returns[i] for i in range(n))

    variance = sum(
        position[i] * position[j] * covariance[i][j]
        for i in range(n)
        for j in range(n)
    )

    risk = math.sqrt(max(variance, 1e-12))
    sharpe = (ret - risk_free) / risk

    return -sharpe


# Initialize particles
positions = [
    normalize([random.random() for _ in range(n)])
    for _ in range(particles)
]

velocities = [
    [random.uniform(-0.1, 0.1) for _ in range(n)]
    for _ in range(particles)
]

pbest = [p[:] for p in positions]
pbest_score = [fitness(p) for p in positions]

gbest = pbest[pbest_score.index(min(pbest_score))][:]


# PSO algorithm
for _ in range(iterations):

    for i in range(particles):

        for j in range(n):

            r1 = random.random()
            r2 = random.random()

            velocities[i][j] = (
                w * velocities[i][j]
                + c1 * r1 * (pbest[i][j] - positions[i][j])
                + c2 * r2 * (gbest[j] - positions[i][j])
            )

            positions[i][j] += velocities[i][j]

            positions[i][j] = max(0, min(1, positions[i][j]))

        positions[i] = normalize(positions[i])

        score = fitness(positions[i])

        if score < pbest_score[i]:
            pbest[i] = positions[i][:]
            pbest_score[i] = score

    gbest = pbest[pbest_score.index(min(pbest_score))][:]


# Calculate final portfolio
portfolio_return = sum(
    gbest[i] * returns[i] for i in range(n)
)

variance = sum(
    gbest[i] * gbest[j] * covariance[i][j]
    for i in range(n)
    for j in range(n)
)

risk = math.sqrt(variance)
sharpe = (portfolio_return - risk_free) / risk


# Output
print("OPTIMAL PORTFOLIO")
print("-------------------------")

for i in range(n):
    print(stocks[i], ":", round(gbest[i] * 100, 2), "%")

print("Total Weight:", round(sum(gbest), 2))
print("Expected Return:", round(portfolio_return * 100, 2), "%")
print("Portfolio Risk:", round(risk * 100, 2), "%")
print("Maximum Sharpe Ratio:", round(sharpe, 4))
