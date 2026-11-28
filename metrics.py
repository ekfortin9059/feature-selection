#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 11:18:41 2026

@author: erinfortin
"""

import time
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
import operators 

def compute_spacing(F):
    ''' 
    Computes the Efficient Set Spacing of a given front as in Schott (1995).
    '''
    
    if len(F) < 2:
        return np.nan
    
    d = np.empty(len(F))
    
    dist_matrix = np.sum(np.abs(F[:, np.newaxis, :] - F[np.newaxis, :, :]), axis=-1)
    np.fill_diagonal(dist_matrix, np.inf)
    d = np.min(dist_matrix, axis=1)
    
    return np.sqrt(np.sum((d - np.mean(d)) ** 2) / (len(F) - 1))


     
def compute_pareto_extremes(data, evaluator):
    '''
    Computes the two extreme solutions of the feature selection problem:
        1. Best score using all features
        2. Best score using a single feature (best individual feature)
    Returns in minimization form: [-score, n_features]
    '''
    # 1. all features
    best_all = evaluator.score(data, np.ones(data.n))
    extreme_1 = np.array([-best_all, data.n])
 
    # 2. best single feature
    best_single = -np.inf
    for i in range(data.n):
        mask = np.zeros(data.n)
        mask[i] = 1
        score = evaluator.score(data, mask)
        if score > best_single:
            best_single = score
    extreme_2 = np.array([-best_single, 1])
 
    return extreme_1, extreme_2   


def compute_spread(F, left_extreme, right_extreme):

    if len(F) < 2:
        return 1.0

    # sort by number of features
    F = F[np.argsort(F[:,1])]

    d = np.linalg.norm(
        np.diff(F, axis=0),
        axis=1
    )

    d_bar = d.mean()

    d_f = np.linalg.norm(F[0] - left_extreme)

    d_l = np.linalg.norm(F[-1] - right_extreme)

    return (
        d_f + d_l + np.sum(np.abs(d-d_bar))) / (d_f + d_l + len(d)*d_bar)



def compute_igdplus(resultsDF):
    results = resultsDF.copy()
    results["igd_plus"] = np.nan

    for (dataset, model), group in results.groupby(["dataset", "model"]):
        all_F = np.vstack(group["F"].values)
        all_F = np.unique(all_F, axis=0)

        ref_front = operators.get_nondominated(all_F)

        ind = IGDPlus(ref_front, zero_to_one=True)

        print(f"\n{dataset} | {model}")
        print(f"Combined Pareto-front solutions: {len(ref_front)}")

        # Count solutions contributed by each algorithm
        for algorithm, alg_group in group.groupby("algorithm"):
            F = np.vstack(alg_group["F"].values)
            F = np.unique(F, axis=0)

            matches = []

            for r in ref_front:
                if np.any(np.all(np.isclose(F, r), axis=1)):
                    matches.append(r)

            print(f"  {algorithm}: {len(matches)}")
            

        # Calculate IGD+
        for idx in group.index:
            F = results.loc[idx, "F"]
            results.loc[idx, "igd_plus"] = ind(F)

    return results
            


def run_metrics(seeds, data, evaluator,ref_point,
                      extreme_1, extreme_2, algorithm, params):
    results = []
    for seed in seeds:
        start = time.time()
        nd_front = algorithm(data, evaluator, params, seed)
        
        end = time.time() - start
        F = np.array([ind.fitness for ind in nd_front.population])
        best_idx  = np.argmin(F[:, 0])   
        worst_idx = np.argmax(F[:, 0])   
        
        results.append({
        "seed":        seed,
        "hypervolume": HV(ref_point=ref_point)(F),
        "spread":      compute_spread(F, extreme_1, extreme_2),
        "spacing":     compute_spacing(F),
        "pf_size":     len(F),
        "time":        end,
        "f1_max":     -F[best_idx,  0],
        "f2_max":      F[best_idx,  1],
        "f1_min":     -F[worst_idx, 0],
        "f2_min":      F[worst_idx, 1],
        "F":           F        })
    return pd.DataFrame(results)
































    
    
    