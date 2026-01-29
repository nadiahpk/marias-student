# Plot the change in the proportion of time the introspection 
# dynamics spends in each strategy-pair state as a function 
# of the introspection-strength parameter delta
#
# Note that this only looks at dynamics of co-author strategy,
# and first-author strategy is assumed fixed ("never").
#
# Take advantage of the symmetry between players by grouping 
# strategy pairs, e.g., sum the time spent in (pavlov_c, pavlov_d)
# with (pavlov_d, pavlov_c) into one probability 
# {pavlov_c, pavlov_d}.

# import pyarrow as pa
import pyarrow.parquet as pq

import numpy as np
import itertools as it

import matplotlib.pyplot as plt
import tol_colors as tc

#import model_fncs as mf


# parameters
# ---

# where the introspection-dynamics stationary distributions are stored
path_in = "introspection_dynamics.parquet"

# where to store plot
# path_out = "introspection_dynamics.pdf"
path_out = "introspection_dynamics.png"


# read in stationary distributions 
# ---

table = pq.read_table(path_in)

# the first column is called "introspection_strength", and all other 
# columns are strategy pairs, e.g., pavlov_c_Vs_pavlov_d


# merge reversed strategy pairs
# ---

strats_cols = [col_name for col_name in table.column_names if col_name != "introspection_strength"]
strat_uniques = {col_name.split("_Vs_")[0] for col_name in strats_cols}
strats_2_cols = {
        strats: list({f"{strats[0]}_Vs_{strats[1]}", f"{strats[1]}_Vs_{strats[0]}"})
        for strats in it.combinations_with_replacement(strat_uniques, 2)
}

strats_2_stationarys = {
        strats: sum(table[col].to_numpy() for col in cols)
        for strats, cols in strats_2_cols.items()
}
nbr_strats = len(strats_2_stationarys)


# plot 
# ---

# NOTE: I bet this would be nicer with ultraplot 
plt.figure(figsize=(5, 4))

deltas = table["introspection_strength"].to_pylist()

cmap = tc.rainbow_discrete(10)
for idx, (strats, stationarys) in enumerate(strats_2_stationarys.items()):
    plt.plot(deltas, stationarys, color=cmap(idx), alpha=0.9, lw=2, label = ", ".join(strats))

plt.legend(loc="lower right", fontsize="x-small")
plt.xlabel(r"introspection strength, $\delta$", fontsize="large")
plt.ylabel("probability", fontsize="large")
plt.xlim((0, 10))
plt.tight_layout()
plt.savefig(path_out)
plt.close("all")
