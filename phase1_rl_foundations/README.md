# Phase 1 — RL Foundations

Core reinforcement learning concepts using CartPole as the test environment.

## Days

| Day | Topic | Key concept |
|-----|-------|-------------|
| [01](day01_environment_setup/) | Environment setup | Gym loop, random agent |
| [02](day02_qlearning/) | Q-learning | Q-table, Bellman equation, ε-greedy |

## Key takeaways

- Gymnasium's `reset` / `step` / `render` loop
- Discretizing continuous state space with `np.digitize`
- Q-table convergence depends heavily on `N_BINS` and hyperparameters

## Up next

- DQN: replace Q-table with a neural network to handle continuous state spaces
