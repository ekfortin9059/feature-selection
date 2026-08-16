#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run and compare algorithms

0. Preliminaries
1. Single-run and plotting of improved FNSGA
2. Single-run and plotting of improved FNSGA
3. Multi-seed run of both algorithms
4. Multi-algorithm comparisons (incl. Pymoo functions) --- TO DO
"""
# =============================================================================
# 0. Preliminaries
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
import time
import pandas as pd
import pickle
 
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import r2_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pymoo.indicators.hv import HV
from scipy.stats import friedmanchisquare
 
from algorithms import *
from data import Data
from parameters import *
from evaluator import ModelEvaluator
import metrics

#%%
# seed and data

seed = 1234
test_data = Data(52)

# model evaluator (linear regression)
# evaluator = ModelEvaluator(LinearRegression(), r2_score)

# modelevaluator (logistic regression)
evaluator = ModelEvaluator(Pipeline([('scaler', StandardScaler()),('model', LogisticRegression(max_iter=1000))]),accuracy_score)

ext_1, ext_2 = metrics.compute_pareto_extremes(test_data, evaluator)
worst_score = max(ext_1[0], ext_2[0])

ref_pt = np.array([
    worst_score,
    test_data.n
])
params = get_algorithm_params("my", "LogReg")

nsga, _,_,_ = make_pymoo_runner(make_nsga2)(test_data, evaluator, params, ref_pt, seed=None, plot=True)


fitness_NSGA = np.array([ind.fitness for ind in nsga.population])

spea2, _,_,_ = make_pymoo_runner(make_spea2)(test_data, evaluator, params, ref_pt, seed=None, plot=True)
fitness_spea2 = np.array([ind.fitness for ind in spea2.population])



result, _, _, history = my_FNSGA(test_data, evaluator, params, ref_pt, seed=None, plot=True)
fitness = np.array([ind.fitness for ind in result.population])

fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(fitness[:, 1], -fitness[:, 0],facecolors="blue",
    edgecolors="blue", label = "Nondominated Set (PF)")
ax.legend(loc='lower right', fontsize=8)

ax.scatter(fitness_spea2[:, 1], -fitness_spea2[:, 0],facecolors="none",
    edgecolors="green", label = "Nondominated Set (PF)")
ax.legend(loc='lower right', fontsize=8)


# ax.scatter(fitness_NSGA[:, 1], -fitness_NSGA[:, 0],facecolors="none",
#     edgecolors="red", label = "Nondominated Set (PF)")
ax.legend(loc='lower right', fontsize=8)
ax.set_title(f'comparison')
ax.set_xlabel('Number of Features')
ax.set_ylabel('Score')
plt.show()
#%% ===========================================================================
# 1. Single Run of My FNSGA (gives plot of pareto front)
# =============================================================================
# evaluator = ModelEvaluator(
#     Pipeline([('scaler', StandardScaler()),
#           ('model', LogisticRegression(max_iter=1000))]),
#     accuracy_score)
# ext_1, ext_2 = metrics.compute_pareto_extremes(test_data, evaluator)
params = get_algorithm_params("my", "LogReg")
start = time.time()
result, fig, ax, history = my_FNSGA(test_data, evaluator, params, ref_pt, seed=seed, plot=False)
print("Single-Run Results: My FNSGA")
print(f"Seed: {seed}")
print(f"Runtime: {time.time() - start:.1f}s")
print(f"Final PF size: {len(result)}")

 
fitness = np.array([ind.fitness for ind in result.population])
hv = HV(ref_point=ref_pt)(fitness)
print(f"Hypervolume: {hv:.4f}")
print("spread =" , metrics.compute_spread(fitness, ext_1, ext_2))
print("spacing =" , metrics.compute_spacing(fitness)) 

if ax is None:
    fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(fitness[:, 1], -fitness[:, 0],facecolors="none",
    edgecolors="black", label = "Nondominated Set (PF)")
ax.legend(loc='lower right', fontsize=8)
ax.set_title(f'My FNSGA\nFinal Iteration and Pareto Front | Seed {seed}')
ax.set_xlabel('Number of Features')
ax.set_ylabel('Score')
plt.show()



#%%

data = Data(275)

data.X.info()

#%% ===========================================================================
# 2. Single Run of Tom's FNSGA
# =============================================================================
# evaluator = ModelEvaluator(
#     Pipeline([('scaler', StandardScaler()),
#           ('model', LogisticRegression(max_iter=1000))]),
#     accuracy_score)
params = get_algorithm_params("replica", "LogReg")

start = time.time()
result, fig, ax = replica_FNSGA(test_data, evaluator,params, seed=seed, plot=False)
print("Single Run Results: Tom's FNSGA")
print(f"Seed: {seed}")
print(f"Runtime: {time.time() - start:.1f}s")
print(f"Final ND set size: {len(result)}")
 
fitness = np.array([ind.fitness for ind in result.population])
hv = HV(ref_point=ref_pt)(fitness)
print(f"Hypervolume: {hv:.4f}")
print("spread =" , metrics.compute_spread(fitness, ext_1, ext_2))
print("spacing =" , metrics.compute_spacing(fitness)) 
if ax is None:
    fig, ax = plt.subplots(figsize=(7, 5))
 
ax.scatter(fitness[:, 1], -fitness[:, 0],facecolors="none",
    edgecolors="black", label = "Final ND Set")
ax.legend(loc='lower right', fontsize=8)
ax.set_title(f"FNSGA Replica\nFinal Iteration and Pareto Front | Seed {seed}")
ax.set_xlabel('Number of Features')
ax.set_ylabel('Score')
plt.show()

 

#%% =============================================================================
# 3. Multi-algorithm comparison run 
# =============================================================================
from algorithms import *

seed_array = np.random.choice(10000, size = 1, replace = False)

algorithms = {"replica": replica_FNSGA, 
              "my": my_FNSGA,
              'nsga2': make_pymoo_runner(make_nsga2),
              'smsemoa':  make_pymoo_runner(make_smsemoa),
              'dnsga2': make_pymoo_runner(make_dnsga2)}

params = {"replica": replica_params.loc["LinReg"], 
          "my": tuned_parameters.loc["LinReg"],
          'nsga2': tuned_parameters.loc["LinReg"],
          'smsemoa': tuned_parameters.loc["LinReg"],
          'dnsga2': tuned_parameters.loc["LinReg"]
          }

results = []
for alg_name, alg in algorithms.items():
    results.append( metrics.run_metrics(seed_array, test_data, evaluator,
                          ref_point, ext_1, ext_2, 
                          alg, params[alg_name]))
    results[-1]["algorithm"] = alg_name
    

df = pd.concat(results)

summary = (df.groupby('algorithm')
             .agg({
                 'hypervolume': ['mean', 'std'],
                 'spacing':     ['mean', 'std'],
                 'spread':      ['mean', 'std'],
                 'pf_size':     ['mean', 'std'],
                 'time':        ['mean', 'std'],
                 'f1_max':      ['mean', 'std'],
                 'f2_max':      ['mean', 'std'],
                 'f1_min':      ['mean', 'std'],
                 'f2_min':      ['mean', 'std'],
                
             })
             .round(4))
summary_df = pd.DataFrame(summary)

# # --- Friedman test ---
# print("\nFriedman test")
# for metric in ['hypervolume', 'spread', 'spacing', 'time']:
#     groups = [
#         df[df['algorithm'] == alg][metric].values
#         for alg in algorithms
#     ]
#     stat, p = friedmanchisquare(*groups)
#     print(f"  {metric:12s}: stat={stat:.4f}, p={p:.4f}")
#%% 
#%%

with open('results.pkl', 'wb') as f:
    pickle.dump(df, f)
print("Full results saved to results.pkl")
 


#The Wilcoxon signed-rank test tests the null hypothesis that two related 
#paired samples come from the same distribution. (from scipy.stats documentation)
from scipy.stats import wilcoxon
print("Wilcoxon signed-rank test")
for metric in ["HV", "spread", "spacing", "time"]:
    my = [r[f"{metric}_my"] for r in results]
    replica = [r[f"{metric}_replica"] for r in results]
    diff = np.subtract(my, replica)
    res = wilcoxon(diff)
    print(f"{metric}: (statistic, p-val) = ({res.statistic:.4f}, {res.pvalue:.8f})")


































