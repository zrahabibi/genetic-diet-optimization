# Daily diet optimisation with a genetic algorithm

A small project: a genetic algorithm that chooses how many grams of each food to eat
in one day. I wrote it from scratch in Python, using only the `random` module and
Matplotlib. The two goals are a low glycemic load and a low cost, and the diet must
meet some daily nutritional limits.

This is an exercise. The nutrition values are approximate, the prices are in made-up
units, and the result is not dietary advice.

## The problem

There are 10 foods (rice, chicken, lentils, apple, bread, egg, milk, olive oil, yogurt
and potato) with calories, protein, fat, carbohydrate, glycemic index and price per
100 g. A diet is the amount of each food in grams, between 0 and 500 g.

Constraints for one day: at least 2000 kcal, at least 50 g of protein and at most 70 g
of fat.

Objectives, both to be minimised: the glycemic load (the sum over the foods of
glycemic index times carbohydrate in grams, divided by 100) and the cost.

## How it works

The genetic algorithm has a population of 50 diets and runs for 100 generations. Parents
are chosen by tournament selection (3 candidates). Crossover is single-point, with a rate
of 0.8. Each amount is mutated with a probability of 0.1 by a small Gaussian step
(50 g), kept between 0 and 500 g. The best 2 diets are copied unchanged into the next
generation.

The fitness has three parts:

- Weighted sum: `w * GL / 100 + (1 - w) * cost / 10`, where `w` is the weight of
  glycemic load. The two objectives are divided by typical values first, so that the
  weights mean something.
- Constraint penalty: 1000 times the relative violation of the constraints, so a diet
  that breaks a limit always loses against one that does not.
- Pareto front: the algorithm is run once for each of 11 weights (0.0, 0.1, ..., 1.0).
  I keep the diets that meet the constraints and plot the ones that no other diet beats
  in both glycemic load and cost.

## Results

All 11 diets met the constraints, and 8 of them are on the Pareto front. The glycemic
load goes from 22.4 to 241.7 and the cost from 5.7 to 22.8.

| GL weight | Glycemic load | Cost | On the front |
|---|---|---|---|
| 0.0 | 241.66 | 5.71 | yes |
| 0.1 | 219.92 | 5.94 | yes |
| 0.2 | 187.89 | 8.11 | no |
| 0.3 | 187.26 | 6.47 | yes |
| 0.4 | 129.98 | 10.57 | yes |
| 0.5 | 65.28 | 17.92 | yes |
| 0.6 | 24.06 | 20.98 | yes |
| 0.7 | 39.87 | 19.66 | yes |
| 0.8 | 29.66 | 22.05 | no |
| 0.9 | 22.43 | 21.93 | yes |
| 1.0 | 24.64 | 22.75 | no |

![Pareto front](results/pareto_front.png)

The cheapest diet (weight 0.0) is rice 309 g, bread 486 g, egg 57 g and olive oil 28 g
(2028 kcal, 59 g protein, 51 g fat). The diet with the lowest glycemic load (weight 0.9)
is chicken 460 g, lentils 227 g, egg 354 g, milk 105 g, yogurt 500 g and olive oil 10 g
(2001 kcal, 263 g protein, 70 g fat). Moving from the first to the second, the glycemic
load falls from 242 to 22 and the cost rises from 5.7 to 21.9.

![Convergence](results/convergence.png)

The second figure shows the best fitness in each generation for a weight of 0.5. It
starts at about 1.43 and settles at about 1.22 after roughly 75 generations.

## Limits

- Each weight is one run of a random algorithm, so the results are not perfectly
  ordered by weight. For example weight 0.9 has a lower glycemic load than weight 1.0,
  and weights 0.2, 0.8 and 1.0 are beaten by another diet.
- A weight of 0.5 does not give the middle of the front. The two scale constants (100 for
  glycemic load and 10 for cost) decide where each weight lands, and 0.5 ends up on the
  low glycemic load side.
- A weighted sum can only find the convex part of a Pareto front. This is not a
  complete multi-objective algorithm such as NSGA-II.
- Some diets are not realistic. There is no upper limit for protein and no rule for
  variety or portion size, so the diet with the lowest glycemic load has 460 g of chicken,
  500 g of yogurt and 263 g of protein.
- Only calories, protein and fat are constrained, and only 10 foods are used.
- The seed is fixed (42), so repeated runs give the same result. A different seed gives
  slightly different diets.
- The glycemic load is computed as glycemic index times carbohydrate divided by 100.
  An earlier version of this code left out the division by 100. That made the glycemic
  load 100 times too big and the best diets broke the fat limit.

## Running it

```
pip install matplotlib
python main.py
```

The program prints the best diet for each weight, shows the figures and saves them in
`results/`. The parameters (population size, generations, constraints, weights) are at
the top of `main.py`.

## Files

- `main.py`: the genetic algorithm, the Pareto analysis and the plots.
- `results/`: the two figures from a run.
