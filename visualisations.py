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
import operators 
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from data import Data

import seaborn as sns
import matplotlib.pyplot as plt
sns.set_theme(style="white", font="serif")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})


datasets = pd.read_excel('datasets.xlsx')
ds_names = datasets["Name"]

alg_labels = {
    "my":       'FNSGA',
    "hfmoea":  'HFMOEA', 
    'nsga2':    'NSGA-II',
    'spea2':    'SPEA2',
    'smsemoa':  'SMS-EMOA',
    'moead':    'MOEA/D' ,
    'dnsga2':   'D-NSGA-II',
    'agemoea2': 'AGE-MOEA2' ,
    'unsga3':   'U-NSGA-III'}

alg_colors = {
    "my":       'tab:blue',
    "hfmoea":  'tab:orange', 
    'nsga2':    'tab:green',
    'spea2':    'tab:red',
    'smsemoa':  'tab:purple',
    'moead':    'tab:brown' ,
    'dnsga2':   'tab:pink',
    'agemoea2': 'tab:gray' ,
    'unsga3':   'tab:cyan'}

alg_markers = {
    "my":       'o',
    "hfmoea":  '*', 
    'nsga2':    's',
    'spea2':    'P',
    'smsemoa':  'X',
    'moead':    '2' ,
    'dnsga2':   'p',
    'agemoea2': '8',
    'unsga3':   '.'}

metrics_list = ["hypervolume", "spread", "spacing", "pf_size", "time", "igd_plus"]

models = ["LogReg", "SVC", "DT", "LinReg"]
labels = {
    "hypervolume": "HV",
    "igd_plus": "IGD$+$",
    "spread": r"$\Delta$",
    "spacing": r"$\delta$",
    "time": "$t$",
    "pf_size": "$|F|$",
}

compiled_results = []
for file in os.listdir("checkpoints"):
    if file.endswith(".pkl"):
        with open(f"checkpoints/{file}", "rb") as f:
            compiled_results.append(pickle.load(f))


if compiled_results:
    results_df = pd.concat(compiled_results, ignore_index=True)
    results_df = metrics.compute_igdplus(results_df)
    results_df.to_csv("results_paper.csv")
#%% boxplots for all metrics
for dataset in ds_names:
    for metric in metrics_list:

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.boxplot(
            data=results_df[results_df["dataset"] == dataset],
            x="model",
            y=metric,
            hue="algorithm",
            hue_order=alg_colors,
            showfliers=False,
            ax=ax
        )

        ax.set_title(f"{dataset} Dataset")
        
        handles, labels = ax.get_legend_handles_labels()
        labels = [alg_labels.get(label, label) for label in labels]
        
        ax.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            title="Algorithm"
        )

        plt.tight_layout()

        plt.savefig(
            f"plots/boxplots/{dataset}_{metric}.pdf",
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)
        
        
#%% wins/ns/loss bar graph
labels = {
    "hypervolume": "HV",
    "igd_plus": "IGD$+$",
    "spread": r"$\Delta$",
    "spacing": r"$\delta$",
    "time": "$t$",
    "pf_size": "$|F|$",
}
frames = []
for metric in metrics_list:
    df = pd.read_csv(f"statistics/{metric}_stats.csv")
    df = df[df["test"] == "Wilcoxon"].copy()
    df["metric"] = metric
    frames.append(df)
wilcox = pd.concat(frames, ignore_index=True)

wilcox["my_win"] = (wilcox["winner"] == "my") & wilcox["significant"]
wilcox["opp_win"] = (wilcox["winner"] != "my") & wilcox["significant"]
wilcox["ns"] = ~wilcox["significant"]
        

for model in models:
    plt.rcParams["font.family"] = "serif"

    fig, ax = plt.subplots(figsize=(8, 6))    
    sub = wilcox[wilcox["model"] == model]

    counts = sub.groupby("metric")[["my_win", "ns", "opp_win"]].sum()
    counts = counts.reindex(metrics_list)  

    ax.bar(range(len(metrics_list)), counts["my_win"], width=0.5, color="darkgreen")
    ax.bar(range(len(metrics_list)), counts["ns"], width=0.5, bottom=counts["my_win"], color="dimgray")
    ax.bar(range(len(metrics_list)), counts["opp_win"], width=0.5, bottom=counts["my_win"] + counts["ns"], color="black")

    ax.set_xticks(range(len(metrics_list)))
    ax.set_xticklabels([labels[metric] for metric in metrics_list])

    ax.tick_params(axis="x", rotation=0)
    ax.set_ylabel("Number of Comparisons")
    plt.savefig(f"plots/visualisations/paper plots/sig_barplot_{model}.png", dpi=200)
    plt.show()
        
        
        
#%% Representative Pareto Fronts

def get_representative_front(sub_df, algorithm):
    a = sub_df[sub_df["algorithm"] == algorithm]
    med = a["hypervolume"].median()
    row = a.iloc[(a["hypervolume"] - med).abs().argmin()]
    F = row["F"]
    features = F[:, 1]
    score = -F[:, 0]
    order = np.argsort(features)
    return features[order], score[order]

ds_choices = ["Superconductivity", "LS Wave Energy Farm"]
# n = {"Ionosphere": 34, "Madelon": 500}
model = "LinReg"


fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
 
for ax, dataset in zip(axes, ds_choices):
    sub = results_df[(results_df["dataset"] == dataset) & (results_df["model"] == model)]
    for alg in alg_labels.keys():
        x, y = get_representative_front(sub, alg)
        ax.plot(x, y, marker=alg_markers[alg], color=alg_colors[alg], label=alg_labels[alg],
                 markersize=5, linewidth=1, alpha=0.85)
    ax.set_xlabel("Number of features selected")
    ax.set_ylabel("Model score")

handles, labels = ax.get_legend_handles_labels()
labels = [alg_labels.get(label, label) for label in labels]

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=3,
    frameon=True,
)

plt.tight_layout()
fig.savefig(
    f"plots/visualisations/paper plots/comparePF{model}_{ds_choices}.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

#%% Master front

model="LinReg"

for dataset in ds_names[4:]:
    master_F, classifications, summary = operators.masterPF(
        results_df,
        dataset=dataset,
        model=model
    )
            
    # table starts here 
    summary_display = summary.copy()
    
    summary_display["nd_percent"] = (
        summary_display["nd_percent"].round(1)
    )
    
    summary_display["dom_percent"] = (
        summary_display["dom_percent"].round(1)
    )
    
    print(f"\n{dataset} ({model})")
    print(summary_display)
    
    
    ## plotting starts here 
    fig, ax = plt.subplots(figsize=(8, 6))
    
    algorithms = classifications["algorithm"].unique()
    
    for algorithm in algorithms:
    
        alg = classifications[
            classifications["algorithm"] == algorithm
        ]
    
        # Dominated solutions
        dom = alg[alg["status"] == "Dominated"]
    
        if len(dom) > 0:
            ax.scatter(
                dom["f2"],
                -dom["f1"],
                marker="o",
                color = alg_colors[algorithm],
                alpha=0.35,
                s=15
            )
    
        # Master-PF solutions
        nd = alg[alg["status"] == "ND"]
    
        if len(nd) > 0:
            ax.scatter(
                nd["f2"],
                -nd["f1"],
                color = alg_colors[algorithm],
                marker="*",
                alpha=.5,
                s=100
            )
    
    ax.set_xlabel("Number of Features")
    ax.set_ylabel("Model Score")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{dataset} | {model}")
    
    
    algorithm_handles = []
    
    for algorithm in algorithms:
    
        alg = classifications[
            classifications["algorithm"] == algorithm
        ]
    
        has_nd = (alg["status"] == "ND").any()
    
        marker = "*" if has_nd else "o"
        markersize = 7 if has_nd else 5
    
        handle = Line2D(
            [0], [0],
            marker=marker,
            linestyle="",
            color=alg_colors[algorithm],
            markersize=markersize,
            label=alg_labels[algorithm]
        )
    
        algorithm_handles.append(handle)
        
    fig.legend(
        handles=algorithm_handles,
        title="Algorithm",
        loc="upper left",
        bbox_to_anchor=(.9, .65),
        fontsize=9
    )
    fig.savefig(
    f"plots/visualisations/paper plots/masterPF_{model}_{dataset}.png",
    dpi=300,
    bbox_inches="tight")


#%%

sns.set_theme(style="white", font="serif")

# Fixed order for every panel
alg_order = list(alg_labels.keys())

model = "LinReg"
metric = "pf_size"
# Dataset/model combinations
panels = [
    # ("classification", "Ionosphere", model),
    # ("classification", "Madelon", model),
    # ("classification", "Darwin", model),
    # ("classification", "Lymphography", model),
    ("regression", "Superconductivity", "LinReg"),
    ("regression", "LS Wave Energy Farm", "LinReg")
]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes = axes.flatten()

for ax, (task, dataset, model) in zip(axes, panels):

    data = results_df[
        (results_df["task"] == task) &
        (results_df["dataset"] == dataset) &
        (results_df["model"] == model)
    ]

    sns.boxplot(
        data=data,
        x="algorithm",
        y= metric,
        order=alg_order,
        hue="algorithm",
        palette=alg_colors,
        legend=False,
        fliersize=2,
        ax=ax
    )

    ax.set_title(f"{dataset} ({model})")
    ax.set_xlabel("")
    ax.set_ylabel(labels[metric])

    ax.set_xticks([])


# Remove unused axes, if any
for ax in axes[len(panels):]:
    ax.remove()
from matplotlib.patches import Patch

legend_handles = [
    Patch(
        facecolor=alg_colors[alg],
        label=alg_labels[alg]
    )
    for alg in alg_order
]

fig.legend(
    handles=legend_handles,
    title="Algorithm",
    loc="lower center",
    ncol=3,
    bbox_to_anchor=(0.5, -.15),
    frameon=False
)

# Leave room for the legend
plt.tight_layout(rect=[0, 0.10, 1, 1])

fig.savefig(
    f"plots/visualisations/paper plots/{metric}_boxplots_grid_{model}.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

#%% spread and spacing table

data = results_df[
    results_df["algorithm"].isin(alg_labels.keys())
].copy()

rows = []

for (dataset, model, algorithm), group in data.groupby(
    ["dataset", "model", "algorithm"]
):

    rows.append({
        "dataset": dataset,
        "model": model,
        "metric": "Spacing",
        "algorithm": alg_labels[algorithm],
        "value": (
            f"{group['spacing'].mean():.2f} ± "
            f"{group['spacing'].std():.2f}"
        )
    })

    rows.append({
        "dataset": dataset,
        "model": model,
        "metric": "Spread",
        "algorithm": alg_labels[algorithm],
        "value": (
            f"{group['spread'].mean():.2f} ± "
            f"{group['spread'].std():.2f}"
        )
    })

summary = pd.DataFrame(rows)

summary = summary.pivot(
    index=["dataset", "model", "metric"],
    columns="algorithm",
    values="value"
).reset_index()

summary.columns.name = None


print(summary)
summary.to_csv("spread_spacing_table_all.csv")


