"""Pathway enrichment of robust-rewired vs fragile-bottleneck gene sets."""
import pandas as pd
import gseapy as gp

res = pd.read_csv("results/oscc_curvdiff_results_symbols.csv")

robust  = res[res["Robustness_Flag"] == True]
fragile = res[res["Robustness_Flag"] == False]

for label, df in [("robust", robust), ("fragile", fragile)]:
    genes = sorted(set(df["Gene_A_symbol"].dropna()) |
                   set(df["Gene_B_symbol"].dropna()))
    print(f"\n=== {label}: {len(genes)} unique symbols ===")
    if len(genes) < 5:
        print("  (too few genes for enrichment — bump K_NEIGHBORS)")
        continue
    enr = gp.enrichr(gene_list=genes,
                     gene_sets=["KEGG_2021_Human", "GO_Biological_Process_2023"],
                     organism="human", outdir=None, no_plot=True)
    top = enr.results.sort_values("Adjusted P-value").head(10)
    top.to_csv(f"results/enrichment_{label}.csv", index=False)
    print(top[["Term", "Adjusted P-value", "Overlap"]].to_string(index=False))
