# 2-player iterated PD game
#

import networkx as nx
import itertools as it
import sympy as sp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# parameters
# ---

nbr_players = 2

# note: all state and strategy IDs are binary integer

# possible states:
#   0: DD 00
#   1: DC 01
#   2: CD 10
#   3: CC 11
state_2_acts = {
        0: (0, 0), 
        1: (0, 1), 
        2: (1, 0), 
        3: (1, 1)
}

# strategies of interest (only 3 of possible 16)
#   0: 0000 allD
#   9: 1001 pavlov
#  15: 1111 allC
strat_2_next_acts = {
        0: (0, 0, 0, 0),
        9: (1, 0, 0, 1),
        15: (1, 1, 1, 1)
}

# payoff to focal (player 1)
state_2_foc_payoff = {
        0: 1, # (0, 0), 
        1: 5, # (0, 1), 
        2: 0, # (1, 0), 
        3: 3, # (1, 1)
}
state_2_oth_payoff = {
        0: 1, # (0, 0), 
        1: 0, # (0, 1), 
        2: 5, # (1, 0), 
        3: 3, # (1, 1)
}

"""
# alternative payoffs for which pavlov wins at high delta
# condition is 2 R > T + P
# see Novak & Sigmund (1993, Nature)
state_2_foc_payoff = {
        0: 1, # (0, 0), 
        1: 5, # (0, 1), 
        2: 0, # (1, 0), 
        3: 4, # (1, 1)
}
state_2_oth_payoff = {
        0: 1, # (0, 0), 
        1: 0, # (0, 1), 
        2: 5, # (1, 0), 
        3: 4, # (1, 1)
}
"""

# deterministic transitions
# ---

strats_2_pre2detstate = dict()
for strats in list(it.combinations_with_replacement(strat_2_next_acts.keys(), 2)):

    foc_next_acts, oth_next_acts = [strat_2_next_acts[strats[i]] for i in range(nbr_players)]

    # get a map from previous to deterministic next state IDs
    pre_2_det_state = dict()

    for pre_state, foc_acts in state_2_acts.items():

        # foc_acts = state_2_acts[state]
        oth_acts = (foc_acts[1], foc_acts[0])

        foc_acts_id = int(''.join(map(str, foc_acts)), 2)
        oth_acts_id = int(''.join(map(str, oth_acts)), 2)

        det_foc_act = foc_next_acts[foc_acts_id]
        det_oth_act = oth_next_acts[oth_acts_id]

        det_state = (det_foc_act, det_oth_act)
        det_state = int(''.join(map(str, det_state)), 2)

        pre_2_det_state[pre_state] = det_state

    # store 
    strats_2_pre2detstate[strats] = pre_2_det_state

    # turn into networkx graph
    G = nx.DiGraph(pre_2_det_state.items())

    # write to dot file
    if False:
        suffix = "_".join(map(str, strats))
        nx.drawing.nx_pydot.write_dot(G, f"within_game_{suffix}.dot")


# for each pair of strategies, find stationary distribution
# ---

nbr_states = len(state_2_acts)
eps = sp.symbols("eps")

strats_2_stat_distn = dict()
for strats, pre_2_det_state in strats_2_pre2detstate.items():

    pre_2_det_state = strats_2_pre2detstate[strats]

    # construct symbolic transition matrix including implementation errors
    # ---

    P = [[sp.Integer(0)] * nbr_states for _ in range(nbr_states)]

    for pre_state, det_state in pre_2_det_state.items():
        det_acts = state_2_acts[det_state]
        for ult_state, ult_acts in state_2_acts.items():
            nbr_correct = sum(det_act == ult_act for det_act, ult_act in zip(det_acts, ult_acts))
            nbr_errors = nbr_players - nbr_correct
            P[pre_state][ult_state] = eps**nbr_errors * (1 - eps) ** nbr_correct


    # find stationary distribution
    # ---

    # TODO NOTE to future self: using the epsilon error to find the 
    # stationary distribution is only necessary if the within-game 
    # deterministic dynamics has more than one attractor. It may be
    # more efficient to count the number of attractors first.

    max_pwr = 2

    # matrix of epsilon coefficients, k_ij
    # where rows i correspond to the state
    # and columns j correspond to the power of epsiol
    coeffs = [
        [sp.symbols(f"k{state_idx}{pwr}") for pwr in range(max_pwr + 1)]
        for state_idx in range(nbr_states)
    ]

    # the stationary distribution expressed as a polynomial in epsilon
    # v_i = k_i0 eps^0 + k_i1 eps^1 + ...
    v = np.array(
        [
            sum(coeffs[state_idx][pwr] * eps**pwr for pwr in range(max_pwr + 1))
            for state_idx in range(nbr_states)
        ]
    )

    # at the stationary distribution, v = vP
    rhsV = list(v @ P)

    # At the stationary distribution, v = rhsV.
    # As the error eps -> 0, the stationary distribution approaches
    # the epsilon-order 0 coefficients, i.e.,
    #   v -> (k_10, k_20, k_30, ...)

    # solve by matching epsilon-power terms

    # first, from normalisation of the stationary distribution,
    # we always have: 1 = k_10 + k_20 + k_30 + ...
    pwr_2_eq0s = {0: [1 - sum(coeffs[state_idx][0] for state_idx in range(nbr_states))]}

    # then, from v = vP, each state has an equation involving various
    # epsilon-order terms:
    #   k_i0 + k_i1 eps + ... = [term]_i0 + [term]_i1 eps + ...
    for state_idx, rhs in enumerate(rhsV):
        pwrs_terms = rhs.as_poly(eps).all_terms()
        for pwr_tuple, term in pwrs_terms:
            pwr = pwr_tuple[0]
            if pwr <= max_pwr:
                eq0 = term - coeffs[state_idx][pwr]
                if eq0 != 0:  # exclude not-useful 0 = 0 equations
                    pwr_2_eq0s.setdefault(pwr, []).append(eq0)

    # we only want to solve the values of k_10, k_20, ...
    wants = [coeffs[state_idx][0] for state_idx in range(nbr_states)]

    # so we match epsilon terms, increasing the epsilon power
    # incrementally, until we have taken into account enough rare
    # sequences of errors that we can obtain the solutions we want
    stationary_distn = list()
    eq0s = list()
    pwr_level = max_pwr # loop always runs
    for pwr_level in range(max_pwr + 1):
        # add to our system of equations
        # coefficient-matching at current power level
        eq0s += pwr_2_eq0s[pwr_level]

        # solve system of equations for epsilon coefficients
        free_coeffs = set.union(*[eq0.free_symbols for eq0 in eq0s])
        soln = sp.solve(eq0s, free_coeffs)  # returns [] if can't

        # check solution
        if all(want in soln for want in wants):
            # got something for each coeff we want
            stationary_distn_temp = [soln[want] for want in wants]
            if all([not propn.free_symbols for propn in stationary_distn_temp]):
                # each something we got had no unknown variables
                stationary_distn = stationary_distn_temp
                break

    # store
    strats_2_stat_distn[strats] = stationary_distn


# for each pair of strategies, find expected payoff to focal and other
# ---

strats_2_foc_pay = dict()
strats_2_oth_pay = dict()
for strats, stationary_distn in strats_2_stat_distn.items():

    strats_2_foc_pay[strats] = sum(
            state_2_foc_payoff[i] * stationary_distn[i] for i in range(nbr_states)
    )
    strats_2_oth_pay[strats] = sum(
            state_2_oth_payoff[i] * stationary_distn[i] for i in range(nbr_states)
    )


# store the stationary distributions and payoffs
# ---

strats_list = list(strats_2_pre2detstate.keys())

stat_distn_numersV = list()
stat_distn_denomsV = list()
foc_pay_numerV = list()
foc_pay_denomV = list()
oth_pay_numerV = list()
oth_pay_denomV = list()
for strats, stationary_distn in strats_2_stat_distn.items():

    # convert the sympy fractions to numerator-denominator integer pairs 
    # so we can store them safely
    stat_distn_numersV.append([int(sp.numer(v)) for v in stationary_distn])
    stat_distn_denomsV.append([int(sp.denom(v)) for v in stationary_distn])

    foc_pay_numerV.append(int(sp.numer(strats_2_foc_pay[strats])))
    foc_pay_denomV.append(int(sp.denom(strats_2_foc_pay[strats])))
    oth_pay_numerV.append(int(sp.numer(strats_2_oth_pay[strats])))
    oth_pay_denomV.append(int(sp.denom(strats_2_oth_pay[strats])))


# write all stationary distributions to parquet file 
table = pa.table({
    "focal_strategy": [strats[0] for strats in strats_list],
    "other_strategy": [strats[1] for strats in strats_list],
    "stationary_distn_numerators": stat_distn_numersV,
    "stationary_distn_denominators": stat_distn_denomsV,
    "focal_payoff_numerator": foc_pay_numerV,
    "focal_payoff_denominator": foc_pay_denomV,
    "other_payoff_numerator": oth_pay_numerV,
    "other_payoff_denominator": oth_pay_denomV,
})

pq.write_table(table, "within_game_stat_distns_payoffs.parquet")

