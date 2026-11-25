import os
import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

BASE = os.path.dirname(os.path.abspath(__file__))
Out = os.path.join(BASE, "Excel")

Data = os.path.join(BASE, "Data")

HOPS_FILE = "GHMM_Decoded_Hops.csv"
MODEL_FILE = "ghmm_model_unseeded.pkl"
X_FILE = "X_train.npy"
LEN_FILE = "len_train.npy"

for f in (HOPS_FILE, MODEL_FILE, X_FILE, LEN_FILE):
    if not os.path.exists(os.path.join(Out, f)):
        raise FileNotFoundError(f"Missing {f} in {Out}. Files there: {os.listdir(Out)}")
    
#validation test to preview each of the column names across the files
# for f in ["AddrTx_edgelist.csv", "txs_features.csv", "TxAddr_edgelist.csv"]:
#     print(f, pd.read_csv(os.path.join(Data, f), nrows=3).columns.tolist()[:15])
    
cols = pd.read_csv(os.path.join(Data, "txs_features.csv"), nrows=1).columns
named = [c for c in cols if not c.startswith(("Local_feature", "Aggregate_feature"))]
print(len(cols), "total columns")
print(f"test{named}")
    
h = pd.read_csv(os.path.join(Out, HOPS_FILE))


#testing how many wallets are illicit
panel = pd.read_csv(os.path.join(Data, "wallet_step_panel.csv"))
steps = panel.groupby("address")["Time step"].nunique()

cls = pd.read_excel(os.path.join(Data, "Wallets_Classes.xlsx")).drop_duplicates("address")
m = steps[steps >= 2].rename("n_steps").to_frame().join(cls.set_index("address")["class"])
print(m["class"].value_counts())   # 1 = illicit, 2 = licit, 3 = unknown



#test number 2
print("\n=== Test 2: illicit rate by split and state ===")
lab = h[h["Class"].isin([1, 2])]
print(lab.groupby(["Split", "State"])["Class"].agg(
    illicit_rate=lambda c: (c == 1).mean(),
    illicit_n = lambda c: (c == 1).sum(),
    labeled_n = "size").round(3))

# ---------- TEST 3: does the sequence add anything beyond clustering? ----------
print("\n=== TEST 3: HMM vs GMM ===")
model = joblib.load(os.path.join(Out, MODEL_FILE))
X_train = np.load(os.path.join(Out, X_FILE))
len_train = np.load(os.path.join(Out, LEN_FILE))

# HMM labels each hop using its path context
hmm_states = model.predict(X_train, len_train)

# GMM: same data, same number of states, no sequence
gmm = GaussianMixture(n_components=model.n_components, covariance_type="diag",
                      random_state=42).fit(X_train)
gmm_states = gmm.predict(X_train)

# Look for ONE dominant cell per row (numbering differs between models)
ct = pd.crosstab(hmm_states, gmm_states, rownames=["HMM"], colnames=["GMM"])
print(ct)
agree = ct.max(axis=1).sum() / len(hmm_states)
print(f"HMM-GMM agreement: {agree:.3f}")

# Same wallet across different paths: does its state ever change?
cons = h.groupby("Address")["State"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
counts = h["Address"].value_counts()
multi = counts[counts > 1].index
same = (cons.loc[multi] == 1).mean()
print(f"Repeat wallets: {len(multi):,} | always in the same state: {same:.3f}")

# ---------- quick read ----------
print("\n=== READ ===")
if agree >= 0.95 and same >= 0.95:
    print("Context barely changes the answer: effectively clustering. Strong case for time-step data.")
elif agree >= 0.80:
    print("Context changes a meaningful minority of calls: partial sequence effect.")
else:
    print("Context changes many calls: the sequence matters a lot.")