# Training Algorithms to Consider

This repo implements **survival-of-the-fittest co-evolution** (similar to Blondie24): a population of MLPs plays paired games against peers, a Hall of Fame of past champions, and baseline anchors (random + heuristic). Top performers survive intact; the rest are replaced via tournament selection, crossover, and self-adaptive Gaussian mutation.

It is simple to reason about, matches the goal directly, and parallelizes cleanly across a GPU with zero replay-buffer or backprop overhead. For stronger play later, three alternatives are worth considering:

| Algorithm | How it learns | Ceiling | Tradeoffs |
|---|---|---|---|
| **Survival-of-the-Fittest (current)** | Tournament selection + crossover + mutation on self-play fitness | Medium-strong (tactically solid when paired with alpha-beta search) | No gradients, easy to inspect/visualize, can plateau without Hall of Fame + anchors |
| **TD-Leaf(lambda) + Alpha-Beta** | Gradient updates on the value net using differences between deep search evaluations at consecutive turns | Strong (classic Chinook/engine style) | Much faster credit assignment per game than GA; needs search in the training loop |
| **AlphaZero-style Self-Play + MCTS** | Policy + value CNN trained on MCTS visit distributions and final game outcomes | Very strong | Highest sample efficiency and peak strength, but slower per game and harder to run cheaply in-browser |
| **OpenAI-ES / CMA-ES** | Perturbs a single parameter vector with antithetic noise and estimates a pseudo-gradient from match outcomes | Strong | Keeps the black-box simplicity and GPU parallelism of evolution while usually converging faster than GA crossover |

If you want the biggest strength jump with minimal complexity, **OpenAI-ES** drops into the existing GPU batch evaluator easily, and **TD-Leaf(lambda)** or **AlphaZero** is the next step up if you want near-perfect tactical play.
