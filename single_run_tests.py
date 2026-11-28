#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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

from hfmoea_alg import run_hfmoea, OPTIONS

#%%
# seed and data
seed = 1111
# print(f"Seed: {seed}")


# LOGISTIC REGRESSION 
data = Data("cancer")
evaluator = ModelEvaluator(Pipeline([('scaler', StandardScaler()),('model', LogisticRegression(max_iter=1000))]),accuracy_score)
params = get_algorithm_params("my", "LogReg")

# # LINEAR REGRESSION 
# data = Data('energy')
# evaluator = ModelEvaluator(LinearRegression(), r2_score)
# params = get_algorithm_params("my", "LinReg")

ext_1, ext_2 = metrics.compute_pareto_extremes(data, evaluator)
ref_pt = np.array([0.0,data.n])

#%% HFMOEA 
start = time.time()
PF_HFMOEA  = run_hfmoea(data, evaluator, params, seed)
print("HFMOEA")
print(f"Runtime: {time.time() - start:.1f}s")
print(f"Final PF size: {len(PF_HFMOEA)}")

 
fitness_HFMOEA = np.array([ind.fitness for ind in PF_HFMOEA.population])
hv = HV(ref_point=ref_pt)(fitness_HFMOEA)
print(f"Hypervolume: {hv:.4f}")
print("Spread =" , metrics.compute_spread(fitness_HFMOEA, ext_1, ext_2))
print("Spacing =" , metrics.compute_spacing(fitness_HFMOEA)) 



#%% FNSGA

start = time.time()
PF_FNSGA = my_FNSGA(data, evaluator, params, seed)
print(f"Runtime: {time.time() - start:.1f}s")
print(f"Final PF size: {len(PF_FNSGA)}")

 
fitness_FNSGA = np.array([ind.fitness for ind in PF_FNSGA.population])
hv = HV(ref_point=ref_pt)(fitness_FNSGA)
print(f"Hypervolume: {hv:.4f}")
print("Spread =" , metrics.compute_spread(fitness_FNSGA, ext_1, ext_2))
print("Spacing =" , metrics.compute_spacing(fitness_FNSGA)) 


#%% PLOT
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(fitness_default[:, 1], -fitness_default[:, 0],facecolors="red",
     edgecolors="red", label = "FNSGA", alpha = 0.5)

ax.scatter(fitness_HFMOEA[:, 1], -fitness_HFMOEA[:, 0],facecolors="blue",
     edgecolors="blue", label = "HFMOEA", alpha = 0.5)

ax.set_xlabel('Number of Features')
ax.set_ylabel('Score')
ax.legend()
ax.set_title("Linear Regression\n LS Wave Energy Farm Dataset")
plt.show()













