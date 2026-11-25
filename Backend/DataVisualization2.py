import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
f = os.path.join(BASE, "Excel", "GHMM_TimeStep_Results.xlsx")

prof  = pd.read_excel(f, sheet_name="State_Profiles", index_col=0)
trans = pd.read_excel(f, sheet_name="Transitions", index_col=0)
summ  = pd.read_excel(f, sheet_name="Summary").set_index("Metric")["Value"]
dec   = pd.read_csv(os.path.join(BASE, "Excel", "GHMM_TimeStep_Decoded.csv"))

names = {0: "Quiet", 1: "Draining", 2: "High-activity", 3: "Pass-through", 4: "Accumulating"}
labels = [names[s] for s in prof.index]

# overall baseline: unique illicit wallets / unique labeled wallets
w = dec.drop_duplicates("address")
w = w[w["class"].isin([1, 2])]
baseline = (w["class"] == 1).mean() * 100

fig, ax = plt.subplots(2, 3, figsize=(20, 11))

# A: before/after (headline)
changed = float(summ["Wallets that change state"]) * 100
sns.barplot(x=["Model 1: lifetime", "Model 2: time-step"], y=[0, changed], ax=ax[0, 0])
for i, v in enumerate([0, changed]):
    ax[0, 0].text(i, v + 1, f"{v:.0f}%", ha="center")
ax[0, 0].set(ylabel="Wallets that change state (%)", title="Time-step data lets wallets change state")

#Data chart for  the illicit rate by state
rates = prof["Illicit_Rate"] * 100
sns.barplot(x=rates, y=labels, orient="h", ax=ax[0, 1])
ax[0, 1].axvline(baseline, ls="--", c="grey")
for i, (v, n) in enumerate(zip(rates, prof["Illicit_N"])):
    ax[0, 1].text(v + 0.05, i, f"{v:.1f}% (n={n})", va="center")
ax[0, 1].set(xlabel="Illicit share of labeled wallets (%)", ylabel="",
             title=f"Illicit rate by behavior (baseline {baseline:.1f}%)")

#Data chart for the transitions
sns.heatmap(trans, annot=True, fmt=".0%", cmap="Blues", cbar=False,
            xticklabels=labels, yticklabels=labels, ax=ax[0, 2])
ax[0, 2].set(xlabel="Next period", ylabel="Current period", title="How behavior changes period to period")

#Data chart for the profiles
feats = prof.drop(columns=["Illicit_Rate", "Illicit_N", "N_Obs"])
sns.heatmap(feats.T, annot=True, fmt="+.1f", cmap="RdBu_r", center=0, vmin=-3, vmax=3,
            xticklabels=labels, ax=ax[1, 0])
ax[1, 0].set(title="What each behavior looks like (z-score)")

#Data chart that compares state mix by step index
mix = pd.crosstab(dec["Step_Index"], dec["state"], normalize="index")
mix = mix[mix.index < 6]                       # first 6 active periods; later ones are thin
mix.columns = [names[c] for c in mix.columns]
mix.plot.bar(stacked=True, ax=ax[1, 1], width=0.75)
ax[1, 1].set(xlabel="Wallet's active period (0 = first)", ylabel="Share", title="Behavior mix over a wallet's life")
ax[1, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)

#Data chart going over the illicit vs licit
ever = pd.read_excel(f, sheet_name="Ever_In_State", index_col=0)
ever.columns = [names[int(c)] for c in ever.columns]
ever.index = ever.index.map({1: "Illicit", 2: "Licit"})
ever.T.plot.bar(ax=ax[1, 2])
ax[1, 2].set(ylabel="Share of wallets that ever entered", title="Behaviors visited: illicit vs licit")

plt.tight_layout()
plt.savefig(os.path.join(BASE, "Excel", "ghmm_timestep_results.png"), dpi=200)