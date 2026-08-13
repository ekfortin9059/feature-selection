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

results = pd.read_csv("results_final.csv")

datasets = pd.read_excel('datasets.xlsx')
names = datasets["Name"]

import seaborn as sns
import matplotlib.pyplot as plt

metrics_list = ["hypervolume", "spread", "spacing", "pf_size", "time", "igd_plus"]

for n in names:
    for m in metrics_list:

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.boxplot(
            data=results[results["dataset"] == n],
            x="model",
            y=m,
            hue="algorithm",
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