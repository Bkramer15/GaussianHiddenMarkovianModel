import os 
import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
Data = os.path.join(BASE, "Data")

print("Loading...")
addr_tx = pd.read_csv(os.path.join(Data, "AddrTx_edgelist.csv"))
tx_addr = pd.read_csv(os.path.join(Data, "TxAddr_edgelist.csv"))
txf = pd.read_csv(os.path.join(Data, "txs_features.csv"),
                usecols=["txId", "Time step", "in_BTC_total",
                        "out_BTC_total", "num_input_addresses", "num_output_addresses", "fees"
                        ])
addr_tx.columns = ["address", "txId"]
tx_addr.columns = ["txId", "address"]

def agg(edges, side):
    m = edges.merge(txf, on="txId", how="inner")
    if side == "sent":
        m["btc_est"] = m["in_BTC_total"] / m["num_input_addresses"].clip(lower=1)
    else:
        m["btc_est"] = m["out_BTC_total"] / m["num_output_addresses"].clip(lower=1)
    g = m.groupby(["address", "Time step"]).agg(n=("txId", "nunique"), btc_est=("btc_est", "sum"))
    return g.add_suffix(f"_{side}")

panel = (agg(addr_tx, "sent")
         .join(agg(tx_addr, "recv"), how="outer")
         .fillna(0)
         .reset_index())

#output 
steps = panel.groupby("address")["Time step"].nunique() #where we discover the 258 number of illicit wallets
multi_ids = steps[steps >= 2].index #keeps only the number of wallets whose id was 2 or more steps
multi = panel[panel["address"].isin(multi_ids)]

print(f"\nwallets : {len(steps):,} | with 2+ active steps: {len(multi_ids):,} ({len(multi_ids)/len(steps):.1%})")
print("Steps per wallet: \n", steps.describe().round(2).to_string())

feats = ["n_sent", "btc_est_sent", "n_recv", "btc_est_recv"]
varies = multi.groupby("address")[feats].nunique().gt(1).mean()
print("\nShare of multi-step wallets where each feature CHANGES:")
print(varies.round(3).to_string())

panel.to_csv(os.path.join(Data, "wallet_step_panel.csv"), index=False)
print(f"\nSaved -> {os.path.join(Data, 'wallet_step_panel.csv')}")