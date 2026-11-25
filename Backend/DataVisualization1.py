import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

f = "Excel/GHMM_Wallet_Results.xlsx" #importing file for data visualizations
prof = pd.read_excel(f, sheet_name="State_Profiles", index_col=0)
trans = pd.read_excel(f, sheet_name="Transitions", index_col=0)
byhop = pd.read_excel(f, sheet_name="State_by_Hop", index_col=0)

fig, ax = plt.subplots(2,2,figsize=(15,11))

#Data chart for the illicit rate
sns.barplot(x=prof["Illicit_Rate"] * 100, y=prof.index.astype(str), orient="h", ax=ax[0,0])
ax[0,0].axvline(prof.loc[0, "Illicit_Rate"] * 100, ls="--", c="grey")
for i,v in enumerate(prof["Illicit_Rate"] * 100):
    ax[0,0].text(v + 0.2, i, f"{v:.1f}%", va="center")
ax[0,0].set(xlabel="Illicit share of labeled hops (%)", ylabel="State")

#Data chart for the Transitions
sns.heatmap(trans, annot=True, fmt=".0%", cmap="Blues", cbar=False, ax=ax[0,1])
ax[0,1].set(xlabel="Next state", ylabel="Current state")

#Data chart for state mixes (pandas)
byhop.plot.bar(stacked=True, ax=ax[1,0], width=0.75)
ax[1,0].set(xlabel="Hop", ylabel="Shares of Hop")

#Data chart for profiles
feats = prof.drop(columns=["Illicit_Rate", "Avg_Hop", "N_Obs"])
sns.heatmap(feats.T, annot=True, fmt="+.1f", cmap="RdBu_r", center=0, vmin=-3, vmax=3, ax=ax[1,1])

plt.tight_layout()
plt.savefig("Excel/ghmm_results.png", dpi=200)
