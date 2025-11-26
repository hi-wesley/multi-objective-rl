# Multi-Objective RL Playground

A tiny, self-contained reproduction of the classic **Deep Sea Treasure** multi-objective reinforcement-learning environment.  
It shows how a plain Q-learning agent paired with linear scalarization can learn different behaviors depending on the trade-off
between collecting treasure and minimizing time spent diving.

## What's Inside
- `submarine.py` – defines the `DeepSeaTreasure` environment, trains a scalarized Q-learning agent for a few weight vectors,
  and finally plots the resulting Pareto front.
- `LICENSE` – MIT; feel free to remix or extend.

## Requirements
- Python 3.9+ (any modern CPython works)
- [`numpy`](https://numpy.org/)
- [`matplotlib`](https://matplotlib.org/)

Install the Python dependencies directly (no extra tooling needed):

```bash
python -m pip install --upgrade pip
python -m pip install numpy matplotlib
```

## Run the Demo

```bash
python submarine.py
```

The script will:
1. Train three policies with different scalarization weights (favoring treasure, balanced, and favoring low time cost).
2. Print the rewards the greedy policy collects at the end of each run.
3. Render a scatter plot where each point represents a solution on the treasure-vs-time Pareto front.

Close the plot window to end the program.

## How It Works
- **Environment** – a 1D dive where each time step increases depth; surfacing early avoids time cost but misses deeper treasure.
- **Rewards** – a vector `[treasure_value, -time_cost]` obtained when surfacing; otherwise `[0, 0]` while diving.
- **Scalarization** – weights such as `(0.7, 0.3)` are applied to compress the reward vector into a single signal for Q-learning.
- **Evaluation** – after training, the learned policy is replayed greedily to gather its final reward vector for plotting.

## Experiment Further
- Edit the `weights` list near the bottom of `submarine.py` to explore new trade-offs or sweep across the Pareto front.
- Adjust `self.treasures` inside `DeepSeaTreasure` to add more goals or change difficulty.
- Modify the Q-learning hyperparameters (`alpha`, `gamma`, `epsilon`) or the episode count to observe stability changes.

## License
Released under the [MIT License](LICENSE).
