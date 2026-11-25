import pandas as pd
import numpy as np
import os
import joblib
from scipy.sparse import csr_matrix
import warnings
from hmmlearn import hmm
# clean terminal
warnings.filterwarnings("ignore", category=DeprecationWarning)

#add class for financial fraud detection
class FFfRegimeDetection:
    def __init__ (self, n_regimes=4):
        self.model = hmm.GaussianHMM(n_components=n_regimes, covariance_type="diag",
                                     n_iter=200, random_state=42)
        
    def fit(self, X, lengths):    #X = stacked hops, lengts = hops per path
        self.model.fit(X,lengths)
        return self
    
    def decode(self, X_path):  #state at every hop
        return self.model.predict(X_path)
    
    def score_per_hop(self, X, lengths):
        return self.model.score(X, lengths) / len(X)
    
    def current_state(self, X_path):  #state at the last hop, no look-ahead
        return self.model.predict_proba(X_path)[-1]

 # Initialize the detector
detector = FFfRegimeDetection(n_regimes=4)

BASE = os.path.dirname(os.path.abspath(__file__))
Data = os.path.join(BASE, "Data")
Out  = os.path.join(BASE, "Excel")

Raw_Features = ["num_txs_as_sender", "num_txs_as receiver", "lifetime_in_blocks",
                "btc_sent_total", "btc_sent_max", "btc_received_total", "btc_received_min",
                "fees_as_share_mean", "blocks_btwn_txs_mean",
                "num_addr_transacted_multiple", "transacted_w_address_mean"]

Derived = ["pass_through_ratio", "blocks_to_first_send"]
Features = Raw_Features + Derived

Hub_degree = 1000
Max_len, Min_len = 8,3
N_Walks = 50_000
Illicit_Seed = False #unseeded rerun test # 1 swtiching from true to false
Split_Step = 34
EPS = 1e-8
rng = np.random.default_rng(42)

print("Loading Data...")
wallets = pd.read_excel(f"{Data}/Wallet_Features.xlsx")
classes = pd.read_excel(f"{Data}/Wallets_Classes.xlsx").drop_duplicates("address")
edges = pd.read_excel(f"{Data}/AddrAddr_edgelist.xlsx")
#time_step = pd.read_excel(f"{Data}/")
# MasterAudit = pd.read_excel(f"{Data}/MM_Audit_GHMM.xlsx")


first_step = wallets.groupby("address")["Time step"].min()
wallets = wallets.drop_duplicates("address").set_index("address")
wallets["Time step"] = first_step
wallets = wallets.drop(columns=["class"], errors="ignore")
wallets = wallets.join(classes.set_index("address")["class"], how="left")
wallets["class"] = wallets["class"].fillna(3).astype(int)
wallets = wallets.reset_index() #calls it does not assign the method

#calculate pass through ratio and blocks to first send 
wallets["pass_through_ratio"] = wallets["btc_sent_total"] / (wallets["btc_received_total"] + EPS)
wallets["blocks_to_first_send"] = (wallets["first_sent_block"] - wallets["first_received_block"]).clip(lower=0)


X_raw = wallets[Features].astype(float).copy()
X_raw["pass_through_ratio"] = np.log(X_raw["pass_through_ratio"] + EPS)
for c in Features:
    if c != "pass_through_ratio":
        X_raw[c] = np.log1p(X_raw[c].clip(lower=0))
X_raw = X_raw.replace([np.inf, -np.inf], np.nan).fillna(0)

idx = pd.Series(np.arange(len(wallets)), index=wallets["address"])
edges.columns = ["src", "dst"] + list(edges.columns[2:])
edges = edges[edges["src"].isin(idx.index) & edges["dst"].isin(idx.index) & (edges["src"] != edges["dst"])]
n = len(wallets)
G = csr_matrix((np.ones(len(edges), dtype=np.int8),
                (idx[edges["src"]].to_numpy(), idx[edges["dst"]].to_numpy())), shape=(n, n))
G.data[:] = 1
out_deg, in_deg = np.diff(G.indptr), np.bincount(G.indices, minlength=n)
hub = (out_deg > Hub_degree) | (in_deg > Hub_degree)
first_sent = wallets["first_sent_block"].fillna(-1).to_numpy()
last_seen = wallets["last_block_appeared_in"].fillna(np.inf).to_numpy()
print(f"Wallets {n:,} | Edges {G.nnz:,} | Hubs {hub.sum():,}")


#random walk along money flow
def walk(start):
    path, seen, u = [start], {start}, start
    while len(path) < Max_len and not hub[u]:
        nbrs = G.indices[G.indptr[u]:G.indptr[u+1]]
        nbrs = nbrs[last_seen[nbrs] >= first_sent[u]]
        
        nbrs = np.array([v for v in nbrs if v not in seen])
        if len(nbrs) == 0:
            break
        u = int(rng.choice(nbrs))
        path.append(u)
        seen.add(u)
    return path

sources = np.where((in_deg == 0) & (out_deg > 0) & ~hub)[0]
seeds = list(rng.choice(sources, size=min(N_Walks, len(sources)), replace=False))
if Illicit_Seed:
    seeds += list(np.where((wallets["class"] == 1).to_numpy() & (out_deg > 0))[0])
paths = [p for p in (walk(int(s)) for s in seeds) if len(p) >= Min_len]
 
# NEW: train/test split by when the path starts (like your train_df < current_date)


start_step = wallets["Time step"].to_numpy()
path_starts = start_step[[p[0] for p in paths]]
Split_Step = int(np.percentile(path_starts,75))
train_paths = [p for p in paths if start_step[p[0]] <= Split_Step]
test_paths = [p for p in paths if start_step[p[0]] > Split_Step]
print(f"Paths {len(paths):,} | train {len(train_paths):,} | test {len(test_paths):,}")
 
 #test case
print(wallets["Time step"].describe())
print(pd.Series(start_step[[p[0] for p in paths]]). describe())
 
 
# KEPT: scale with TRAIN stats only (prevents look-ahead bias)
train_wallets = np.unique(np.concatenate(train_paths))
mu = X_raw.iloc[train_wallets].mean()
sd = X_raw.iloc[train_wallets].std().replace(0, 1)
Z = ((X_raw - mu) / sd).to_numpy()
Z = np.clip(Z, -10, 10)
print("Z finite:", np.isfinite(Z).all(), "| max |Z|:", np.abs(Z).max().round(2))
 
 
def stack(ps):
    return np.vstack([Z[p] for p in ps]), np.array([len(p) for p in ps])
 
 
X_train, len_train = stack(train_paths)
detector.fit(X_train, len_train)

#addition to help load work to disk to minimize having to recompute
joblib.dump(detector.model, f"{Out}/ghmm_model_unseeded.pkl")
np.save(f"{Out}/X_train.npy", X_train)
np.save(f"{Out}/len_train.npy", len_train)

 
results_log = []
print("Starting Path loop...")
 
# 2. PATH LOOP (replaces walk-forward loop)
for split, ps in (("train", train_paths), ("test", test_paths)):
    for pid, p in enumerate(ps):
        states = detector.decode(Z[p])
        for hop, (w_i, st) in enumerate(zip(p, states)):
            results_log.append({
                "Split": split,
                "Path": pid,
                "Hop": hop,
                "Address": wallets.at[w_i, "address"],
                "Class": int(wallets.at[w_i, "class"]),
                "State": int(st),
                "Is_Hub": bool(hub[w_i]),
            })
 
print("Finished Path loop...")
 
# 3. METRICS (replaces MSE / MAPE)
res_df = pd.DataFrame(results_log)
labeled = res_df[res_df["Class"].isin([1, 2])]
 
profiles = pd.DataFrame(detector.model.means_, columns=Features).round(2)
profiles["Illicit_Rate"] = labeled.groupby("State")["Class"].apply(lambda c: (c == 1).mean()).round(3)
profiles["Avg_Hop"] = res_df.groupby("State")["Hop"].mean().round(2)
profiles["N_Obs"] = res_df.groupby("State").size()
profiles.index.name = "State"
 
transitions = pd.DataFrame(detector.model.transmat_).round(3)
transitions.index.name = "From_State"
 
state_by_hop = pd.crosstab(res_df["Hop"], res_df["State"], normalize="index").round(3)
 
X_test, len_test = stack(test_paths) if test_paths else (None, None)
summary = pd.DataFrame({
    "Metric": ["Train paths", "Test paths", "Train logL per hop", "Test logL per hop", "Converged"],
    "Value": [len(train_paths), len(test_paths),
              round(detector.score_per_hop(X_train, len_train), 4),
              round(detector.score_per_hop(X_test, len_test), 4) if test_paths else None,
              detector.model.monitor_.converged],
})
 
print("\nSTATE PROFILES (z-score means) — name states from these:")
print(profiles.T.to_string())
print("\nTRANSITIONS:")
print(transitions.to_string())
print("\n", summary.to_string(index=False))
 
# hop-level rows are too many for Excel -> CSV; summaries -> Excel
res_df.to_csv(f"{Out}/GHMM_Decoded_Hops.csv", index=False)



#addition
h = pd.read.csv()

with pd.ExcelWriter(f"{Out}/GHMM_Wallet_Results.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    profiles.to_excel(xw, sheet_name="State_Profiles")
    transitions.to_excel(xw, sheet_name="Transitions")
    state_by_hop.to_excel(xw, sheet_name="State_by_Hop")
print(f"\nDONE. Saved {Out}/GHMM_Wallet_Results.xlsx and GHMM_Decoded_Hops.csv")
 