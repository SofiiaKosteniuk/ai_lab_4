import numpy as np
import random
import json
import os
import matplotlib.pyplot as plt


# ================================================================
# 1. ANT COLONY OPTIMIZATION
# ================================================================
class AntColonyOptimizer:
    def __init__(self, dist_matrix, n_ants, alpha, beta, rho, q_const):
        self.dist_matrix = dist_matrix
        self.n_cities = len(dist_matrix)
        self.n_ants = n_ants
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q_const = q_const
        self.pheromone = np.ones((self.n_cities, self.n_cities))

    def run(self, iterations):
        best_path = None
        best_distance = float('inf')

        for _ in range(iterations):
            all_paths = self._construct_solutions()
            self._update_pheromones(all_paths)

            for path, distance in all_paths:
                if distance < best_distance:
                    best_distance = distance
                    best_path = list(path)

            self.pheromone *= (1 - self.rho)

        return best_path, best_distance

    def _construct_solutions(self):
        all_paths = []
        for _ in range(self.n_ants):
            path = self._build_ant_path()
            all_paths.append((path, self._calculate_distance(path)))
        return all_paths

    def _build_ant_path(self):
        start_city = random.randint(0, self.n_cities - 1)
        path = [start_city]
        visited = {start_city}

        while len(path) < self.n_cities:
            current = path[-1]
            next_city = self._select_next_city(current, visited)
            path.append(next_city)
            visited.add(next_city)

        return path

    def _select_next_city(self, current, visited):
        probabilities = []

        for city in range(self.n_cities):
            if city not in visited:
                tau = self.pheromone[current][city] ** self.alpha
                eta = (1.0 / self.dist_matrix[current][city]) ** self.beta
                probabilities.append(tau * eta)
            else:
                probabilities.append(0)

        total = sum(probabilities)

        if total == 0:
            return random.choice([c for c in range(self.n_cities) if c not in visited])

        probabilities = [p / total for p in probabilities]
        return np.random.choice(range(self.n_cities), p=probabilities)

    def _calculate_distance(self, path):
        distance = 0
        for i in range(len(path)):
            distance += self.dist_matrix[path[i - 1]][path[i]]
        return distance

    def _update_pheromones(self, all_paths):
        for path, distance in all_paths:
            contribution = self.q_const / distance
            for i in range(len(path)):
                self.pheromone[path[i - 1]][path[i]] += contribution


# ================================================================
# 2. MAP GENERATION / LOADING
# ================================================================
def generate_and_save_map(filename="map_data.json"):
    n = random.randint(25, 35)
    matrix = np.random.randint(10, 101, size=(n, n))
    np.fill_diagonal(matrix, 0)
    matrix = (matrix + matrix.T) // 2

    with open(filename, "w") as f:
        json.dump(matrix.tolist(), f)

    return np.array(matrix)


def load_map(filename="map_data.json"):
    if os.path.exists(filename):
        with open(filename, "r") as f:
            return np.array(json.load(f))
    return None


# ================================================================
# 3. VISUALIZATION (FIXED CIRCLE VERSION)
# ================================================================
def plot_path(best_path):
    n = len(best_path)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.cos(angles)
    y = np.sin(angles)

    coords = list(zip(x, y))   # ✔ FIX: стабільна відповідність

    plt.figure(figsize=(8, 8))

    # nodes
    plt.scatter(x, y, s=120, c="#2E86AB",
                edgecolors="black", linewidths=1.2, zorder=3)

    # labels
    for i in range(n):
        plt.text(
            x[i] * 1.08,
            y[i] * 1.08,
            str(i),
            ha="center",
            va="center",
            fontsize=10,
            color="#222222"
        )

    # edges
    for i in range(1, n):
        a = best_path[i - 1]
        b = best_path[i]

        plt.plot(
            [coords[a][0], coords[b][0]],
            [coords[a][1], coords[b][1]],
            color="#E76F51",
            linewidth=2,
            alpha=0.85
        )

    # closing edge
    a = best_path[-1]
    b = best_path[0]

    plt.plot(
        [coords[a][0], coords[b][0]],
        [coords[a][1], coords[b][1]],
        color="#E76F51",
        linewidth=2,
        alpha=0.85
    )

    # START / END
    start = best_path[0]
    end = best_path[-1]

    plt.scatter(x[start], y[start], s=250, c="#2ECC71",
                edgecolors="black", linewidths=1.5, zorder=4)
    plt.text(x[start] * 1.15, y[start] * 1.15, "START",
             fontsize=11, color="#2ECC71", fontweight="bold", ha="center")

    plt.scatter(x[end], y[end], s=250, c="#E74C3C",
                edgecolors="black", linewidths=1.5, zorder=4)
    plt.text(x[end] * 1.15, y[end] * 1.15, "END",
             fontsize=11, color="#E74C3C", fontweight="bold", ha="center")

    plt.title("Ant Colony Optimization - Best Route", fontsize=14)
    plt.axis("off")
    plt.gca().set_facecolor("#F7F7F7")
    plt.tight_layout()
    plt.show()


# ================================================================
# 4. MAIN
# ================================================================
if __name__ == "__main__":
    matrix = load_map()

    if matrix is None:
        matrix = generate_and_save_map()

    aco = AntColonyOptimizer(
        dist_matrix=matrix,
        n_ants=20,
        alpha=1,
        beta=3,
        rho=0.5,
        q_const=100
    )

    best_path, best_distance = aco.run(iterations=100)

    print("Best distance:", best_distance)
    print("Best path:", best_path)

    plot_path(best_path)
    

print("CHECK PATH:")
for i in range(len(best_path)):
    print(best_path[i], end=" -> ")
print(best_path[0])