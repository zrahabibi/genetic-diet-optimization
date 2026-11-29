"""Daily diet optimisation with a genetic algorithm written from scratch.

The diet is a list of food amounts in grams. The goal is to keep the glycemic load
(GL) and the cost low while meeting daily nutritional constraints.

How the three parts fit together:
  - Weighted-sum fitness: GL and cost are scaled to a similar size and added with
    weights (w for GL, 1 - w for cost).
  - Constraint penalties: a diet that breaks a constraint gets a large penalty.
  - Pareto front analysis: the GA is run for several weights, and the non-dominated
    diets among the results are plotted as a GL versus cost trade-off.

Educational example. Nutrition values are approximate and prices are in made-up units.
It is not dietary advice.
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt


# ==========================================
# 1. Food Dataset
# Nutritional values and prices per 100 grams
# ==========================================

foods = [
    {"name": "Rice", "calories": 130, "protein": 2.7, "fat": 0.3, "carb": 28, "gi": 73, "price": 0.5},
    {"name": "Chicken", "calories": 165, "protein": 31, "fat": 3.6, "carb": 0, "gi": 0, "price": 2.5},
    {"name": "Lentils", "calories": 116, "protein": 9, "fat": 0.4, "carb": 20, "gi": 32, "price": 1.2},
    {"name": "Apple", "calories": 52, "protein": 0.3, "fat": 0.2, "carb": 14, "gi": 36, "price": 0.8},
    {"name": "Bread", "calories": 265, "protein": 9, "fat": 3.2, "carb": 49, "gi": 75, "price": 0.6},
    {"name": "Egg", "calories": 155, "protein": 13, "fat": 11, "carb": 1.1, "gi": 0, "price": 0.7},
    {"name": "Milk", "calories": 42, "protein": 3.4, "fat": 1, "carb": 5, "gi": 31, "price": 0.4},
    {"name": "Olive Oil", "calories": 884, "protein": 0, "fat": 100, "carb": 0, "gi": 0, "price": 3.0},
    {"name": "Yogurt", "calories": 59, "protein": 10, "fat": 0.4, "carb": 3.6, "gi": 35, "price": 0.9},
    {"name": "Potato", "calories": 77, "protein": 2, "fat": 0.1, "carb": 17, "gi": 78, "price": 0.5},
]

NUM_FOODS = len(foods)


# ==========================================
# 2. Parameters
# ==========================================

MIN_GRAM = 0
MAX_GRAM = 500

POPULATION_SIZE = 50
GENERATIONS = 100

MUTATION_RATE = 0.1
MUTATION_STEP = 50      # standard deviation of a mutation, in grams
CROSSOVER_RATE = 0.8
TOURNAMENT_SIZE = 3
ELITE_SIZE = 2          # best individuals copied unchanged to the next generation

# Daily constraints
MIN_CALORIES = 2000
MIN_PROTEIN = 50        # grams
MAX_FAT = 70            # grams

# Typical sizes of the two objectives, used to bring them to a similar scale
GL_SCALE = 100
COST_SCALE = 10

# A violation of 1% of a constraint costs 10 fitness points, which is more than
# any gain in the objectives, so feasible diets always win
PENALTY_WEIGHT = 1000

# Weight given to glycemic load; the weight of cost is (1 - w)
GL_WEIGHTS = [i / 10 for i in range(11)]

SEED = 42
OUTPUT_DIR = Path("results")


# ==========================================
# 3. Individual and Population Creation
# ==========================================

def create_individual():
    """Generate a random individual representing food quantities."""
    return [
        random.uniform(MIN_GRAM, MAX_GRAM)
        for _ in range(NUM_FOODS)
    ]


def create_population(size):
    """Create an initial population of random individuals."""
    return [create_individual() for _ in range(size)]


# ==========================================
# 4. Nutrition and Cost Calculation
# ==========================================

def calculate_nutrition(individual):
    """Calculate total calories, protein, fat, glycemic load, and cost."""

    total_calories = 0
    total_protein = 0
    total_fat = 0
    total_gl = 0
    total_cost = 0

    for i in range(NUM_FOODS):
        amount = individual[i] / 100
        food = foods[i]

        total_calories += amount * food["calories"]
        total_protein += amount * food["protein"]
        total_fat += amount * food["fat"]
        # glycemic load = GI * available carbohydrate (g) / 100
        total_gl += amount * food["carb"] * food["gi"] / 100
        total_cost += amount * food["price"]

    return total_calories, total_protein, total_fat, total_gl, total_cost


# ==========================================
# 5. Constraint Handling and Fitness Function
# ==========================================

def constraint_violation(individual):
    """Total relative violation of the constraints (0 if all are met)."""

    calories, protein, fat, _, _ = calculate_nutrition(individual)

    violation = 0

    if calories < MIN_CALORIES:
        violation += (MIN_CALORIES - calories) / MIN_CALORIES

    if protein < MIN_PROTEIN:
        violation += (MIN_PROTEIN - protein) / MIN_PROTEIN

    if fat > MAX_FAT:
        violation += (fat - MAX_FAT) / MAX_FAT

    return violation


def is_feasible(individual):
    """True if the diet meets all nutritional constraints."""
    return constraint_violation(individual) == 0


def fitness(individual, gl_weight):
    """Weighted-sum fitness (lower is better) with a constraint penalty."""

    _, _, _, gl, cost = calculate_nutrition(individual)

    objective = gl_weight * gl / GL_SCALE + (1 - gl_weight) * cost / COST_SCALE
    penalty = PENALTY_WEIGHT * constraint_violation(individual)

    return objective + penalty


# ==========================================
# 6. Selection
# ==========================================

def selection(population, gl_weight):
    """Select a parent using tournament selection."""

    candidates = random.sample(population, TOURNAMENT_SIZE)

    return min(candidates, key=lambda ind: fitness(ind, gl_weight))


# ==========================================
# 7. Crossover and Mutation
# ==========================================

def crossover(parent1, parent2):
    """Apply single-point crossover to two parent individuals."""

    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, NUM_FOODS - 1)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

        return child1, child2

    return parent1[:], parent2[:]


def mutation(individual):
    """Randomly change food quantities by a small Gaussian step."""

    for i in range(NUM_FOODS):
        if random.random() < MUTATION_RATE:
            change = random.gauss(0, MUTATION_STEP)
            individual[i] = min(MAX_GRAM, max(MIN_GRAM, individual[i] + change))

    return individual


# ==========================================
# 8. New Generation Creation
# ==========================================

def create_new_generation(population, gl_weight):
    """Generate a new population using elitism, selection, crossover, and mutation."""

    ranked = sorted(population, key=lambda ind: fitness(ind, gl_weight))
    new_population = [ind[:] for ind in ranked[:ELITE_SIZE]]

    while len(new_population) < POPULATION_SIZE:
        parent1 = selection(population, gl_weight)
        parent2 = selection(population, gl_weight)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:
            new_population.append(child2)

    return new_population


def run_ga(gl_weight):
    """Run the genetic algorithm for one weight; return the best diet and its history."""

    population = create_population(POPULATION_SIZE)
    best_fitness_history = []

    for _ in range(GENERATIONS):
        population = create_new_generation(population, gl_weight)
        best = min(population, key=lambda ind: fitness(ind, gl_weight))
        best_fitness_history.append(fitness(best, gl_weight))

    best = min(population, key=lambda ind: fitness(ind, gl_weight))

    return best, best_fitness_history


# ==========================================
# 9. Pareto Front Analysis
# ==========================================

def dominates(ind1, ind2):
    """Check whether ind1 dominates ind2 in both objectives."""

    _, _, _, gl1, cost1 = calculate_nutrition(ind1)
    _, _, _, gl2, cost2 = calculate_nutrition(ind2)

    better_or_equal = (gl1 <= gl2) and (cost1 <= cost2)
    strictly_better = (gl1 < gl2) or (cost1 < cost2)

    return better_or_equal and strictly_better


def pareto_front(solutions):
    """Extract non-dominated solutions from a list of diets."""

    front = []

    for ind in solutions:
        dominated = False

        for other in solutions:
            if dominates(other, ind):
                dominated = True
                break

        if not dominated:
            front.append(ind)

    return front


def plot_pareto(solutions, front):
    """Plot all feasible results and the Pareto front for glycemic load and cost."""

    def gl_cost(diets):
        values = [calculate_nutrition(ind) for ind in diets]
        return [v[4] for v in values], [v[3] for v in values]

    cost_all, gl_all = gl_cost(solutions)
    cost_front, gl_front = gl_cost(front)

    # draw the front as a line, ordered by cost
    order = sorted(range(len(front)), key=lambda i: cost_front[i])
    cost_line = [cost_front[i] for i in order]
    gl_line = [gl_front[i] for i in order]

    plt.figure()
    plt.scatter(cost_all, gl_all, color="lightgray", label="all feasible results")
    plt.plot(cost_line, gl_line, "o-", color="red", label="Pareto front")
    plt.title("Pareto Front: Glycemic Load vs Cost")
    plt.xlabel("Cost")
    plt.ylabel("Glycemic Load")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "pareto_front.png", dpi=150)
    plt.show()


def plot_convergence(history, gl_weight):
    """Plot the best fitness in each generation."""

    plt.figure()
    plt.plot(history)
    plt.title(f"GA Convergence (GL weight {gl_weight})")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.savefig(OUTPUT_DIR / "convergence.png", dpi=150)
    plt.show()


# ==========================================
# 10. Diet Plan Display
# ==========================================

def print_readable_diet(individual):
    """Display food quantities and the nutritional summary."""

    print("\nRecommended Diet Plan:")

    for i in range(NUM_FOODS):
        amount = individual[i]

        if amount > 0.05:
            print(f"{foods[i]['name']}: {amount:.1f} g")

    calories, protein, fat, gl, cost = calculate_nutrition(individual)

    print("\nNutrition Summary:")
    print(f"Calories: {calories:.2f}")
    print(f"Protein: {protein:.2f} g")
    print(f"Fat: {fat:.2f} g")
    print(f"Glycemic Load: {gl:.2f}")
    print(f"Cost: {cost:.2f}")


# ==========================================
# 11. Main Execution
# ==========================================

if __name__ == "__main__":

    random.seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Run the genetic algorithm once for each weight
    results = {}
    histories = {}

    for gl_weight in GL_WEIGHTS:
        best, history = run_ga(gl_weight)
        results[gl_weight] = best
        histories[gl_weight] = history

        _, _, _, gl, cost = calculate_nutrition(best)
        print(
            f"GL weight {gl_weight:.1f} | GL {gl:7.2f} | Cost {cost:6.2f} | "
            f"Feasible: {is_feasible(best)}"
        )

    # Keep only diets that meet all constraints
    feasible = [ind for ind in results.values() if is_feasible(ind)]

    # Extract the Pareto-optimal diets
    front = pareto_front(feasible)

    print(f"\nFeasible results: {len(feasible)} of {len(results)}")
    print(f"Number of Pareto solutions: {len(front)}")

    plot_convergence(histories[0.5], 0.5)
    plot_pareto(feasible, front)

    # Display three example diets: the cheapest and the lowest-GL diet among all
    # feasible results, and the diet found with equal weights
    cheapest = min(feasible, key=lambda ind: calculate_nutrition(ind)[4])
    lowest_gl = min(feasible, key=lambda ind: calculate_nutrition(ind)[3])

    print("\n--- Lowest cost ---")
    print_readable_diet(cheapest)

    print("\n--- Equal weights (GL weight 0.5) ---")
    print_readable_diet(results[0.5])

    print("\n--- Lowest glycemic load ---")
    print_readable_diet(lowest_gl)
