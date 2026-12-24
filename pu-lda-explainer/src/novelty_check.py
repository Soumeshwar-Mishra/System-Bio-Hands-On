from _quiet import *
import pandas as pd, numpy as np

def main():
    preds = pd.read_csv("results/top_novel_predictions_CLEAN.csv")
    all_df = pd.read_csv("data/website_alldata.tsv", sep="\t", low_memory=False)

    # build lookup set of (lncRNA, disease) from all-data
    all_pairs = set(zip(all_df["ncRNA Symbol"].astype(str),
                        all_df["Disease Name"].astype(str)))

    preds["in_alldata"] = [
        (str(r.lncRNA), str(r.disease)) in all_pairs
        for r in preds.itertuples()
    ]
    preds["truly_novel"] = ~preds["in_alldata"]

    print(f"Total predictions: {len(preds)}")
    print(f"  Already in all-data (not novel): {preds['in_alldata'].sum()}")
    print(f"  Truly novel: {preds['truly_novel'].sum()}")
    print("\nTruly novel predictions:")
    print(preds[preds["truly_novel"]][
        ["lncRNA","disease","PU_score","uncertainty_std",
         "lncRNA_known_degree","lncRNA_train_degree"]].to_string(index=False))

    preds.to_csv("results/top_novel_predictions_CHECKED.csv", index=False)
    print(f"\nSaved results/top_novel_predictions_CHECKED.csv")

if __name__ == "__main__":
    main()
