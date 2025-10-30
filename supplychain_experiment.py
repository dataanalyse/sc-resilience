PARAM_GRID = {
    "N": [100, 300, 500],                    # network size
    "network_type": ["scale_free"],
    "avg_degree": [2,4,6,8],              # ~average degree
    "disruption_severity": [0.10, 0.30, 0.50, 0.70],
    "p_infection": [0.20, 0.40, 0.60, 0.80],
    "p_recovery": [0.20, 0.40, 0.60, 0.80],
}
REPS = 1                                    # replications per scenario
T_STAR = 50                                  # horizon for Avg Functionality
MAX_STEPS = 500                              # safety cap
SAVE_TS = True                              # set True to save time-series per run
OUT_DIR = "out_experiment_finer_time_slice"
SUBSTEPS = 5  # e.g., 5x finer time resolution


import os, itertools, hashlib, json, csv, random
import numpy as np
import networkx as nx
from datetime import datetime

os.makedirs(OUT_DIR, exist_ok=True)


def _per_substep_prob(p, substeps):
    # Convert a per-step probability to an equivalent per-substep probability
    if p <= 0: return 0.0
    if p >= 1: return 1.0
    return 1.0 - (1.0 - p) ** (1.0 / substeps)

def make_graph(N, network_type, avg_degree):
    if network_type == "scale_free":
        m = max(1, avg_degree // 2)
        G = nx.barabasi_albert_graph(N, m)
    elif network_type == "small_world":
        k = max(2, (avg_degree // 2) * 2)
        p = 0.1
        G = nx.watts_strogatz_graph(N, k, p)
    elif network_type == "random":
        p = avg_degree / (N - 1)
        G = nx.erdos_renyi_graph(N, p)
    else:
        raise ValueError("network_type")
    return G

def baseline_apl(G):
    if not nx.is_connected(G):
        L = G.subgraph(max(nx.connected_components(G), key=len))
    else:
        L = G
    return nx.average_shortest_path_length(L) if L.number_of_nodes() > 1 else np.inf

def largest_connected_component_of_healthy(G, state):
    healthy_nodes = [i for i, s in enumerate(state) if s != 1]
    if not healthy_nodes:
        return 0, np.inf
    H = G.subgraph(healthy_nodes)
    if H.number_of_nodes() == 0:
        return 0, np.inf
    comps = list(nx.connected_components(H))
    L = H.subgraph(max(comps, key=len))
    lcc_size = L.number_of_nodes()
    apl = nx.average_shortest_path_length(L) if lcc_size > 1 else np.inf
    return lcc_size, apl

def performance_indicators(G, state, apl_base):
    N = G.number_of_nodes()
    pct_healthy = float(np.sum(state != 1)) / N
    lcc_size, apl = largest_connected_component_of_healthy(G, state)
    lcc_norm = lcc_size / N
    eff_ratio_norm = 0.0
    if apl not in (0, np.inf) and apl_base not in (0, np.inf):
        eff_ratio_norm = (lcc_size / apl) / (N / apl_base)
    return (pct_healthy, lcc_norm, eff_ratio_norm)

def step(G, state, p_infection, p_recovery, rng):
    N = len(state)
    new_state = state.copy()
    for u in range(N):
        if state[u] == 0:
            if any(state[v] == 1 for v in G.neighbors(u)) and rng.random() < p_infection:
                new_state[u] = 1
        elif state[u] == 1:
            if rng.random() < p_recovery:
                new_state[u] = 2
    return new_state

def fully_recovered(state):
    return np.all((state == 0) | (state == 2))

def resilience_from_series(series, T_star):
    series = np.array(series)     # shape (T, 3)
    T = len(series) - 1
    # pad or trim for AF
    if len(series) < T_star:
        pad = np.tile(series[-1], (T_star - len(series), 1))
        series_Tstar = np.vstack([series, pad])
    else:
        series_Tstar = series[:T_star]
    def metrics(col):
        y0 = float(series[0, col])
        y_full = float(series[:, col].min())
        return {
            "Robust_init": y0,
            "Robust_full": y_full,
            "Recovery_time": int(T),
            "Avg_functionality": float(series_Tstar[:, col].mean()),
        }
    return {
        "healthy_pct": metrics(0),
        "lcc_norm":    metrics(1),
        "eff_ratio":   metrics(2),
    }

def run_one_scenario(scn, rep_idx, T_star, max_steps, save_ts=False):
    # deterministic seed from scenario+rep
    key = json.dumps(scn, sort_keys=True) + f":{rep_idx}"
    seed = int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31-1)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Build graph
    G = make_graph(scn["N"], scn["network_type"], scn["avg_degree"])
    apl_base = baseline_apl(G)
    # convert per-step params to per-substep params
    p_inf_sub = _per_substep_prob(scn["p_infection"], SUBSTEPS)
    p_rec_sub = _per_substep_prob(scn["p_recovery"], SUBSTEPS)


    # Init states: 0=susceptible,1=disrupted,2=immune
    state = np.zeros(scn["N"], dtype=np.int8)
    k0 = max(1, int(scn["disruption_severity"] * scn["N"]))
    init_nodes = rng.sample(range(scn["N"]), k0)
    state[init_nodes] = 1

    # simulate
    # series = []
    # steps = 0
    # while steps < max_steps and not fully_recovered(state):
    #     series.append(performance_indicators(G, state, apl_base))
    #     state = step(G, state, scn["p_infection"], scn["p_recovery"], rng)
    #     steps += 1
    # series.append(performance_indicators(G, state, apl_base))


    series = [performance_indicators(G, state, apl_base)]

    # simulate with finer substeps
    for _macro in range(max_steps):
        for _ in range(SUBSTEPS):
            state = step(G, state, p_inf_sub, p_rec_sub, rng)
            series.append(performance_indicators(G, state, apl_base))
            if fully_recovered(state):
                break
        if fully_recovered(state):
            break

    rez = resilience_from_series(series, T_star)

    # flatten metrics for CSV
    flat = dict(scn)
    flat.update({
        "rep": rep_idx,
        "seed": seed,
        # Healthy%
        "H_Robust_init": rez["healthy_pct"]["Robust_init"],
        "H_Robust_full": rez["healthy_pct"]["Robust_full"],
        "H_Recovery_time": rez["healthy_pct"]["Recovery_time"],
        "H_Avg_functionality": rez["healthy_pct"]["Avg_functionality"],
        # LCC norm
        "L_Robust_init": rez["lcc_norm"]["Robust_init"],
        "L_Robust_full": rez["lcc_norm"]["Robust_full"],
        "L_Recovery_time": rez["lcc_norm"]["Recovery_time"],
        "L_Avg_functionality": rez["lcc_norm"]["Avg_functionality"],
        # Eff ratio
        "E_Robust_init": rez["eff_ratio"]["Robust_init"],
        "E_Robust_full": rez["eff_ratio"]["Robust_full"],
        "E_Recovery_time": rez["eff_ratio"]["Recovery_time"],
        "E_Avg_functionality": rez["eff_ratio"]["Avg_functionality"],
    })

    if save_ts:
        # run_id = f'{scn["network_type"]}_N{scn["N"]}_deg{scn["avg_degree"]}_sev{scn["disruption_severity"]}_pi{scn["p_infection"]}_pr{scn["p_recovery"]}_rep{rep_idx}'
        run_id = f'{scn["network_type"]}_N{scn["N"]}_deg{scn["avg_degree"]}_sev{scn["disruption_severity"]}_pi{scn["p_infection"]}_pr{scn["p_recovery"]}_ss{SUBSTEPS}_rep{rep_idx}'
        np.save(os.path.join(OUT_DIR, f"{run_id}_series.npy"), np.array(series))

    return flat

from itertools import product

def grid_dicts(grid):
    keys = list(grid.keys())
    for vals in product(*[grid[k] for k in keys]):
        yield dict(zip(keys, vals))

def run_experiment(param_grid, reps, T_star, max_steps, save_ts=False):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = os.path.join(OUT_DIR, f"resilience_summary_{timestamp}.csv")

    # Prepare CSV header from one sample row
    sample_scn = next(grid_dicts(param_grid))

    sample_row = run_one_scenario(sample_scn, 0, T_star, max_steps, save_ts)
    fieldnames = list(sample_row.keys())
    # Write header
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    # Iterate all scenarios × reps
    count = 0
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        for scn in grid_dicts(param_grid):
            for r in range(reps):                
                print(f"Run #{count}")
                row = run_one_scenario(scn, r, T_star, max_steps, save_ts)
                writer.writerow(row)
                count += 1

    print(f"Wrote {count} rows to {out_csv}")
    return out_csv

# Run it
if __name__ == "__main__":
    csv_path = run_experiment(PARAM_GRID, REPS, T_STAR, MAX_STEPS, SAVE_TS)
    print("Summary CSV:", csv_path)
