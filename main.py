
import random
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
# 2. Genetic Algorithm Parameters
# ==========================================

MIN_GRAM = 0
MAX_GRAM = 500

POPULATION_SIZE = 50
GENERATIONS = 100

MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8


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
    """Calculate total calories, nutrients, glycemic load, and cost."""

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
        total_gl += amount * food["carb"] * food["gi"]
        total_cost += amount * food["price"]

    return total_calories, total_protein, total_fat, total_gl, total_cost


# ==========================================
# 5. Constraint Handling and Fitness Function
# ==========================================

def constraint_penalty(individual):
    """Penalize solutions that violate nutritional constraints."""

    calories, protein, fat, gl, cost = calculate_nutrition(individual)

    penalty = 0

    if calories < 2000:
        penalty += (2000 - calories) * 10

    if protein < 50:
        penalty += (50 - protein) * 10

    if fat > 70:
        penalty += (fat - 70) * 10

    return penalty


def fitness(individual):
    """Evaluate an individual using a weighted-sum fitness function."""

    _, _, _, gl, cost = calculate_nutrition(individual)
    penalty = constraint_penalty(individual)

    w1 = 0.5
    w2 = 0.5

    return w1 * gl + w2 * cost + penalty


# ==========================================
# 6. Selection
# ==========================================

def selection(population):
    """Select a parent using tournament selection."""

    tournament_size = 3
    candidates = random.sample(population, tournament_size)

    candidates.sort(key=fitness)

    return candidates[0]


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
    """Randomly modify food quantities based on the mutation rate."""

    for i in range(NUM_FOODS):
        if random.random() < MUTATION_RATE:
            individual[i] = random.uniform(MIN_GRAM, MAX_GRAM)

    return individual


# ==========================================
# 8. New Generation Creation
# ==========================================

def create_new_generation(population):
    """Generate a new population using selection, crossover, and mutation."""

    new_population = []

    while len(new_population) < POPULATION_SIZE:
        parent1 = selection(population)
        parent2 = selection(population)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:
            new_population.append(child2)

    return new_population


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


def pareto_front(population):
    """Extract non-dominated solutions from the population."""

    front = []

    for ind in population:
        dominated = False

        for other in population:
            if dominates(other, ind):
                dominated = True
                break

        if not dominated:
            front.append(ind)

    return front


def plot_pareto(front):
    """Visualize the Pareto front for glycemic load and cost."""

    gl_values = []
    cost_values = []

    for ind in front:
        _, _, _, gl, cost = calculate_nutrition(ind)

        gl_values.append(gl)
        cost_values.append(cost)

    plt.figure()
    plt.scatter(cost_values, gl_values, color="red")
    plt.title("Pareto Front: GL vs Cost")
    plt.xlabel("Cost")
    plt.ylabel("Glycemic Load")
    plt.show()


# ==========================================
# 10. Diet Plan Display
# ==========================================

def print_readable_diet(individual):
    """Display food quantities and the nutritional summary."""

    print("\nRecommended Diet Plan:")

    for i in range(NUM_FOODS):
        amount = individual[i]

        if amount > 0:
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

    # Initialize the population
    population = create_population(POPULATION_SIZE)

    best_fitness_history = []

    # Run the genetic algorithm
    for generation in range(GENERATIONS):

        population = create_new_generation(population)

        best = min(population, key=fitness)
        best_fitness_history.append(fitness(best))

        print(
            f"Generation {generation + 1} | "
            f"Best Fitness: {fitness(best):.2f}"
        )

    # Find the best solution in the final population
    best = min(population, key=fitness)

    print("\nBest Solution Found:")
    print(best)

    # Plot the fitness convergence
    plt.figure()
    plt.plot(best_fitness_history)
    plt.title("GA Convergence")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.show()

    # Extract and visualize Pareto-optimal solutions
    front = pareto_front(population)

    print(f"\nNumber of Pareto solutions: {len(front)}")

    plot_pareto(front)

    # Display the best diet plan
    print_readable_diet(best)

    # Display the first five Pareto solutions
    print("\n--- Some Pareto Diets ---")

    for i, ind in enumerate(front[:5]):
        print(f"\nPareto Diet {i + 1}:")
        print_readable_diet(ind)