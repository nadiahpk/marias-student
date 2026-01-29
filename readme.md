# Introspection dynamics between three strategies in an iterated Prisoner's Dilemma 

Code written to help out [Maria Kleshnina](https://www.qut.edu.au/about/our-people/academic-profiles/maria.kleshnina)'s student.

## Quick start

This repository contains 3 scripts, which can be run one after another to obtain the stationary distribution of strategies in the introspection dynamics.
The stationary strategy distribution is plotted as a function of introspection strength in `introspection_dynamics.pdf`.

1. `calc_within_game_dynamics.py`
    - for every pair of strategies, calculates the within-game stationary distribution of action states and expected payoffs to each player 
    - uses [my method](https://nadiah.org/2025/11/18/analytic-stationary) for finding the stationary distribution as the implementation error $\varepsilon \rightarrow 0$
    - outputs:
        1. graphs of the deterministic dynamics between each strategy pair, named `within_game_[strategy_1]_[strategy_2].dot`
        2. stationary distributions and expected payoffs stored in `within_game_stat_distns_payoffs.parquet`
2. `calc_introspection_dynamics.py`
    - using the expected payoffs, finds the stationary distribution of strategies arising from the introspection dynamics for a range of introspection-strengths $\delta$
    - output: `introspection_dynamics.parquet`
3. `plot_introspection_dynamics.py`
    - uses `introspection_dynamics.parquet` to plot the stationary distribution of strategies as a function of introspection-strength $\delta$
    - output: `introspection_dynamics.pdf`.

Note that actions are indexed 0 for defect, 1 for cooperate,
and action states and strategies are indexed as their binary integer.
For example, if player 1 defects and player 2 cooperates,
that is the action state $01$ which is indexed as state 1.
The strategy Pavlov responds to previous action states $0, 1, 2, 3$ with $1, 0, 0, 1$, respectively,
and therefore the strategy Pavlov is indexed as strategy 9.

## Result 

I have used the payoffs you chose

|   | C | D |
|---|---|---|
| C | 3, 3 | 0, 5 |
| D | 5, 0 | 1, 1 |

Given the payoff matrix above,
the expected payoffs to your three strategies are

|         | 0: all D | 9: Pavlov | 15: all C |
|---------|----------|----------|----------|
| 0: all D | 1, 1 | 3, 1/2 | 5, 0 |
| 9: Pavlov | 1/2, 3 | 3, 3 | 4, 3/2 |
| 15: all C | 0, 5 | 3/2, 4 | 3, 3 |

The figure below summarises how the stationary distribution of strategies varies with introspection strength.

![probability of strategy vs introspection strength](introspection_dynamics.png)
