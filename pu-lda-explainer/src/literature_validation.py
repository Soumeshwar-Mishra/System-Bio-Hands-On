from _quiet import *
import pandas as pd, requests, time, json

def pubmed_count(lnc, disease):
    term = f'"{lnc}"[Title/Abstract] AND "{disease}"[Title/Abstract]'
    try:
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": term, "retmode": "json"},
            timeout=15
        )
        r.raise_for_status()
        return int(r.json()["esearchresult"]["count"])
    except Exception as e:
        return -1

def main():
    df = pd.read_csv("results/top_novel_predictions_CHECKED.csv")
    print(f"Querying PubMed for {len(df)} predictions...\n")
    counts = []
    for i, r in enumerate(df.itertuples()):
        c = pubmed_count(r.lncRNA, r.disease)
        counts.append(c)
        time.sleep(0.35)  # rate limit
        if i < 10 or c > 0:
            print(f"  {r.lncRNA:15s} x {r.disease[:35]:35s}  hits={c}")
    df["pubmed_hits"] = counts
    df["literature_supported"] = df["pubmed_hits"] > 0
    df.to_csv("results/top_novel_predictions_LIT.csv", index=False)

    n_sup = df["literature_supported"].sum()
    print(f"\n{n_sup}/{len(df)} predictions have published co-mentions")
    print(f"Mean hits: {df['pubmed_hits'].mean():.1f}")

if __name__ == "__main__":
    main()
