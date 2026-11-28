#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
using computational results, complete statistical testing between algorithms using
friedman test and (if significant) pairwise wilcoxon tests

@author: erinfortin
"""

import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
import os
import pickle 
from itertools import combinations
from metrics import *

def run_statistics(results, metric, baseline="my"):
    '''
    compare all other algorithms to mine using friedman test, then if sig 
    result,apply pairwise wilcoxon test and further the holm correction 
    for multiple comparisons
    '''

    stats = []

    # analyse each dataset/model separately
    for (dataset, model), group in results.groupby(["dataset", "model"]):

        pivot = group.pivot(
            index="seed",
            columns="algorithm",
            values=metric
        )

        # remove seeds with missing values
        pivot = pivot.dropna()

        # need at least two algorithms
        if pivot.shape[1] < 2:
            continue

        algs = list(pivot.columns)

        # Friedman test
        stat, p = friedmanchisquare(*[pivot[a] for a in algs])

        stats.append({
            "dataset": dataset,
            "model": model,
            "metric": metric,
            "test": "Friedman",
            "algorithm": None,
            "statistic": stat,
            "pvalue": p,
            "corrected_p": None,
            "significant": p < 0.05
        })

        # Post-hoc tests
        if p < 0.05 and baseline in algs:

            comparisons = []
            pvals = []

            for alg in algs:

                if alg == baseline:
                    continue
                
                # wilcoxon test 
                stat_w, p_w = wilcoxon(pivot[baseline],pivot[alg])
                
                
                baseline_med = pivot[baseline].median()
                alg_med = pivot[alg].median()
                
                maximise = { "hypervolume": True, "pf_size": True, "spread": False, "spacing": False, "time": False, "igd_plus":False, "igd_plus_noMy":False}
                
                if maximise[metric]:
                    winner = baseline if baseline_med > alg_med else alg
                    median_diff = baseline_med - alg_med
                else:
                    winner = baseline if baseline_med < alg_med else alg
                    median_diff = alg_med - baseline_med   
                comparisons.append((alg, stat_w, winner, median_diff))
                pvals.append(p_w)

            # Holm correction: multiple comparisons (seeds) often give at least one false positive (0.05 sig level)
            # holm-bonferroni correction controls the family-wise error rate
            reject, p_corr, _, _ = multipletests(
                pvals,
                alpha=0.05,
                method="holm"
            )

            for (alg, stat_w, winner, median_diff), raw_p, corr_p, sig in zip(comparisons, pvals, p_corr, reject): 
                stats.append({"dataset": dataset, 
                              "model": model, 
                              "metric": metric, 
                              "test": "Wilcoxon", 
                              "algorithm": alg, 
                              "statistic": stat_w, 
                              "pvalue": raw_p, 
                              "corrected_p": corr_p, 
                              "significant": sig, 
                              "winner": winner,
                              "median_diff": median_diff })

    return pd.DataFrame(stats)

def run_pairwise_statistics(results, metric):
    stats = []

    for (dataset, model), group in results.groupby(["dataset", "model"]):

        pivot = group.pivot(index="seed", columns="algorithm", values=metric).dropna()
        algs = list(pivot.columns)
        if len(algs) < 2:
            continue

        pairs = list(combinations(algs, 2))
        pvals = []
        raw = []

        for alg1, alg2 in pairs:
            stat_w, p_w = wilcoxon(pivot[alg1], pivot[alg2])
            raw.append((alg1, alg2, stat_w))
            pvals.append(p_w)

        reject, p_corr, _, _ = multipletests(pvals, alpha=0.05, method="holm")

        for (alg1, alg2, stat_w), raw_p, corr_p, sig in zip(raw, pvals, p_corr, reject):
            stats.append({
                "dataset": dataset, "model": model, "metric": metric,
                "alg1": alg1, "alg2": alg2, "statistic": stat_w,
                "pvalue": raw_p, "corrected_p": corr_p, "significant": sig
            })

    return pd.DataFrame(stats)


def compute_avg_ranks(results, metric, maximise):
    means = results.groupby(["dataset", "model", "algorithm"])[metric].mean().reset_index()
    pivot = means.pivot(index=["dataset", "model"], columns="algorithm", values=metric).dropna()
    ranks = pivot.rank(axis=1, ascending=not maximise)
    return ranks.mean(axis=0).sort_values()

#%% 
compiled_results = []
for file in os.listdir("checkpoints"):
    if file.endswith(".pkl"):
        with open(f"checkpoints/{file}", "rb") as f:
            compiled_results.append(pickle.load(f))


if compiled_results:
    results = pd.concat(compiled_results, ignore_index=True)
    results = compute_igdplus(results)
    #results.to_csv("results_final.csv")

#%%
metrics = ["hypervolume","spread","spacing","time","pf_size", "igd_plus"]
maximise = { "hypervolume": True, "pf_size": True, "spread": False, "spacing": False, "time": False, "igd_plus":False}

summary_rows = []
avg_ranks = {}
for metric in metrics:

    stats = run_statistics(results, metric)

    stats.to_csv(f"statistics/{metric}_stats.csv", index=False)

    wilcox = stats[stats["test"] == "Wilcoxon"].copy()

    wilcox["baseline_win"] = (
        (wilcox["winner"] == "my") &
        wilcox["significant"]
    )

    wilcox["opponent_win"] = (
        (wilcox["winner"] != "my") &
        wilcox["significant"]
    )

    wilcox["ns"] = ~wilcox["significant"]

    s = (
        wilcox.groupby("algorithm")
              .agg(
                  baseline_wins=("baseline_win", "sum"),
                  opponent_wins=("opponent_win", "sum"),
                  ns=("ns", "sum")
              )
              .reset_index()
    )

    s["metric"] = metric

    summary_rows.append(s)
    
    
    # pairwise for CD diagrams
    pairwise = run_pairwise_statistics(results, metric)
    avg_ranks[metric] = compute_avg_ranks(results, metric, maximise[metric])
    pairwise.to_csv(f"statistics/{metric}_pairwise.csv", index=False)


summary_df = pd.concat(summary_rows, ignore_index=True)

summary_df.to_csv("statistics/summary.csv", index=False)



summary_table = (
    summary_df
    .set_index(["algorithm", "metric"])[
        ["baseline_wins", "opponent_wins", "ns"]
    ]
    .unstack("metric")
)
summary_table = summary_table.swaplevel(0, 1, axis=1)
summary_table = summary_table.sort_index(axis=1, level=0)

summary_table = summary_table.rename(columns={
    "baseline_wins": "W",
    "opponent_wins": "L",
    "ns": "NS"
}, level=1)

summary_table.to_csv("statistics/table.csv")



