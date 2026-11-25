import os
import warnings
import numpy as np
import pandas as pd
import joblib
from hmmlearn import hmm

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "Data")
OUT = os.path.join(BASE, "Excel")
os.makedirs(OUT, exist_ok=True)

RAW = ["n_sent", "n_recv", "btc_est_sent", "btc_est_recv"]
DERIVED = ["pass_through_step", "send_share"]
FEATURES = RAW + DERIVED
EPS = 1e-8


class RegimeDetector:
    def __init__(self, n_regimes=4, n_restarts=10, n_iter=200):
        self.n_regimes = n_regimes
        self.n_restarts = n_restarts
        self.n_iter = n_iter
        self.model = None

    def fit(self, X, lengths):
        best, best_ll = None, -np.inf
        for seed in range(self.n_restarts):
            m = hmm.GaussianHMM(n_components=self.n_regimes, covariance_type="diag",
                                n_iter=self.n_iter, random_state=seed)
            m.fit(X, lengths)
            if not m.monitor_.converged:
                continue
            ll = m.score(X, lengths)
            if ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError(f"No restart converged for k={self.n_regimes}")
        self.model = best
        return self

    def bic(self, X, lengths):
        k, d = self.n_regimes, X.shape[1]
        n_params = (k - 1) + k * (k - 1) + 2 * k * d  # start probs + transitions + means + diag variances
        return -2 * self.model.score(X, lengths) + n_params * np.log(len(X))

    def decode(self, X_seq):
        return self.model.predict(X_seq)

    def score_per_step(self, X, lengths):
        return self.model.score(X, lengths) / len(X)

    def current_state(self, X_seq):
        return self.model.predict_proba(X_seq)[-1]  # last-step posterior = filtered state


def build_features(df):
    df = df.copy()
    df["send_share"] = df["n_sent"] / (df["n_sent"] + df["n_recv"] + EPS)
    df["pass_through_step"] = (df["btc_est_sent"] / (df["btc_est_recv"] + EPS)).clip(0, 10)
    for c in RAW:
        df[c] = np.log1p(df[c].clip(lower=0))
    return df


def to_sequences(df, id_col="wallet_id", t_col="time_step", min_len=3):
    df = df.sort_values([id_col, t_col])
    df = df[df.groupby(id_col)[t_col].transform("size") >= min_len]
    lengths = df.groupby(id_col, sort=True).size().to_numpy()
    X = df[FEATURES].to_numpy(dtype=float)
    mu, sd = X.mean(0), X.std(0) + EPS  # fit on train only once you split
    return (X - mu) / sd, lengths, df, (mu, sd)


panel = pd.read_csv(os.path.join(DATA, "wallet_step_panel.csv"))
labels = pd.read_excel(os.path.join(DATA, "Wallets_Classes.xlsx"))  # validation only

panel = build_features(panel)
print(panel.columns.tolist())
X, lengths, panel, scaler = to_sequences(panel, id_col="address", t_col="Time step")

results = {}
for k in (3, 4, 5):
    det = RegimeDetector(n_regimes=k).fit(X, lengths)
    results[k] = (det, det.bic(X, lengths))
    print(f"k={k}  BIC={results[k][1]:.1f}  LL/step={det.score_per_step(X, lengths):.4f}")

best_k = min(results, key=lambda k: results[k][1])
det = results[best_k][0]
panel["state"] = det.model.predict(X, lengths)

# ---------------- EXPORT ----------------
panel = panel.merge(labels.drop_duplicates("address")[["address", "class"]], on="address", how="left")
panel["class"] = panel["class"].fillna(3).astype(int)            # 1 illicit, 2 licit, 3 unknown
panel["Step_Index"] = panel.groupby("address").cumcount()        # 0 = wallet's first active step

lab = panel[panel["class"].isin([1, 2])]

# per-wallet illicit rate by state (each wallet counted once per state it visited)
wallet_state = lab.drop_duplicates(["address", "state"])
profiles = pd.DataFrame(det.model.means_, columns=FEATURES).round(2)
profiles["Illicit_Rate"] = wallet_state.groupby("state")["class"].apply(lambda c: (c == 1).mean()).round(3)
profiles["Illicit_N"] = wallet_state.groupby("state")["class"].apply(lambda c: (c == 1).sum())
profiles["N_Obs"] = panel.groupby("state").size()
profiles.index.name = "State"

transitions = pd.DataFrame(det.model.transmat_).round(3)
transitions.index.name = "From_State"

changed = (panel.groupby("address")["state"].nunique() > 1).mean()

ever = (panel.assign(v=1).pivot_table(index="address", columns="state", values="v", aggfunc="max")
        .fillna(0).join(panel.groupby("address")["class"].first()))
ever_by_class = ever[ever["class"].isin([1, 2])].groupby("class").mean().round(3)

summary = pd.DataFrame({
    "Metric": ["Chosen k", "Wallets", "Wallet-steps", "LL per step", "Wallets that change state"],
    "Value": [best_k, len(lengths), len(X), round(det.score_per_step(X, lengths), 4), round(changed, 3)],
})

panel[["address", "Time step", "Step_Index", "state", "class"]].to_csv(
    os.path.join(OUT, "GHMM_TimeStep_Decoded.csv"), index=False)
with pd.ExcelWriter(os.path.join(OUT, "GHMM_TimeStep_Results.xlsx")) as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    profiles.to_excel(xw, sheet_name="State_Profiles")
    transitions.to_excel(xw, sheet_name="Transitions")
    ever_by_class.to_excel(xw, sheet_name="Ever_In_State")
print(summary.to_string(index=False))
print("Saved GHMM_TimeStep_Results.xlsx and GHMM_TimeStep_Decoded.csv")

print(pd.DataFrame(det.model.means_, columns=FEATURES).round(2))  # name states from these

joblib.dump({"model": det.model, "scaler": scaler, "features": FEATURES},
            os.path.join(OUT, f"ghmm_timestep_k{best_k}.joblib"))