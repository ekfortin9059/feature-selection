#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 30 08:04:05 2026

@author: erinfortin

Initial visualisations of results
"""

import pickle
import os
import pandas as pd
import numpy as np 
import metrics



import seaborn as sns
import matplotlib.pyplot as plt

compiled_results = []
for file in os.listdir("checkpoints"):
    if file.endswith(".pkl"):
        with open(f"checkpoints/{file}", "rb") as f:
            compiled_results.append(pickle.load(f))


if compiled_results:
    results_df = pd.concat(compiled_results, ignore_index=True)
    results_df = metrics.compute_igdplus(results_df)
    results_df.to_csv("results_final.csv")



datasets = pd.read_excel('datasets.xlsx')
names = datasets["Name"]


metrics_list = ["hypervolume", "spread", "spacing", "pf_size", "time", "igd_plus"]
alg_colors = {
    "my":       'tab:blue',
    "replica":  'tab:orange', 
    'nsga2':    'tab:green',
    'spea2':    'tab:red',
    'smsemoa':  'tab:purple',
    'moead':    'tab:brown' ,
    'dnsga2':   'tab:pink',
    'agemoea2': 'tab:gray' ,
    'unsga3':   'tab:cyan'}

# boxplots for all metrics
for n in names:
    for m in metrics_list:

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.boxplot(
            data=results_df[results_df["dataset"] == n],
            x="model",
            y=m,
            hue="algorithm",
            hue_order=alg_colors,
            showfliers=False,
            ax=ax
        )

        ax.set_title(f"{n} Dataset")
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            title="Algorithm"
        )

        plt.tight_layout()

        plt.savefig(
            f"plots/{n}_{m}.pdf",
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)
        
