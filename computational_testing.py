#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-dataset testing 

@author: erinfortin
"""

from algorithms import *
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import r2_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import Data
from parameters import *
from evaluator import ModelEvaluator
from hfmoea_alg import run_hfmoea
import metrics
import time
import os
import pickle
from joblib import Parallel, delayed

def run_single_task(task_tuple, data, evaluator, 
                    ref_point, extreme_1, extreme_2, param_dict):
    
    dataset_name, model_name, alg_name, alg_function, seed, task = task_tuple
    
    output_file = f"checkpoints/run_{dataset_name}_{model_name}_{alg_name}_{seed}.pkl"
    if os.path.exists(output_file):
        return None
    
    try:                
        metrics_df = metrics.run_metrics(
            np.array([seed]), data, evaluator,
            ref_point, extreme_1, extreme_2,
            alg_function, param_dict
        )
        metrics_df["dataset"] = dataset_name
        metrics_df['task'] = task
        metrics_df['model'] = model_name
        metrics_df['algorithm'] = alg_name
        
        with open(output_file, 'wb') as f:
            pickle.dump(metrics_df, f)
            
        return metrics_df
    
    except Exception as e:
        print(f"\nERROR on {dataset_name} | {model_name} | {alg_name} | seed {seed}")
        print(f"Exception type: {type(e).__name__}")
        print(f"Exception args: {e.args}")
        print(f"Exception: {repr(e)}")
    
        import traceback
        traceback.print_exc()
    
        raise



if __name__ == '__main__':
    
    os.makedirs('checkpoints', exist_ok=True)
    
    seed_file = 'checkpoints/seeds.npy'
    if os.path.exists(seed_file):
        seeds = np.load(seed_file)
    else:
        found = {int(f[:-4].rsplit('_', 1)[1]) for f in os.listdir('checkpoints')
                 if f.startswith('run_') and f.endswith('.pkl')}
        if len(found) == 20:
            seeds = np.array(sorted(found))
        else:
            if found:
                print(f"WARNING: found {len(found)} distinct seeds in checkpoints "
                      f"(expected 20); drawing new seeds.")
            seeds = np.random.choice(10000, size = 20, replace = False)
        np.save(seed_file, seeds)
    datasets = pd.read_excel('datasets.xlsx')  
                    

    algorithms = {"my": my_FNSGA,
                  'hfmoea':  run_hfmoea ,
                  'nsga2': make_pymoo_runner(make_nsga2),
                  'spea2': make_pymoo_runner(make_spea2),
                  'smsemoa':  make_pymoo_runner(make_smsemoa),
                  'moead': make_pymoo_runner(make_moead),
                  'dnsga2':  make_pymoo_runner(make_dnsga2),
                  'agemoea2': make_pymoo_runner(make_agemoea2),
                  'unsga3':  make_pymoo_runner(make_unsga3)
                  }

    evaluators = {
        'regression':{
            'LinReg': ModelEvaluator(LinearRegression(), r2_score)
            },
        
        'classification':{
            'LogReg': ModelEvaluator(
                Pipeline([('scaler', StandardScaler()),
                      ('model', LogisticRegression(max_iter=1000))]),
                accuracy_score),
            
            'SVC': ModelEvaluator(
                Pipeline([('scaler', StandardScaler()),
                      ('model', SVC(kernel='rbf'))]), 
                accuracy_score),
            
            'DT': ModelEvaluator(DecisionTreeClassifier(max_depth=5, random_state=0), accuracy_score)
        }
    }

    all_tasks = []
    dataset_cache = {}
    
    print("Loading data and evaluating pareto extremes and ref point")
    
    for _, ds_row in datasets.iterrows():
        dataset_id = ds_row["ID"]
        dataset_name = ds_row["Name"]
        task = ds_row["Task"]
        task_evaluators = evaluators[task] # classification or regression data set
        
        #save previous evaluations of loading data and calculating extreme/ref points
        if dataset_id not in dataset_cache:
            print(f"Importing dataset {dataset_name}")
            start_time = time.time()
            data = Data(dataset_id)
            cached_evaluations = {}
            
            for model_name, evaluator in task_evaluators.items():
                ext_1, ext_2 = metrics.compute_pareto_extremes(data, evaluator)
                ref_pt = np.array([0.0,data.n])
                
                cached_evaluations[model_name] = {
                    "evaluator": evaluator,
                    "extreme_1": ext_1,
                    "extreme_2": ext_2,
                    "ref_point": ref_pt
                    }
            dataset_cache[dataset_id] = {"data": data, "evaluations": cached_evaluations}
            
            for model_name in task_evaluators.keys():
                for alg_name, alg_function in algorithms.items():
                    param_dict = get_algorithm_params(alg_name, model_name)
                    for seed in seeds:
                        all_tasks.append((dataset_name, model_name, alg_name, alg_function, seed, task, dataset_id, param_dict))
    
    print("Completed data loading")
                   
    tasks_to_run = []
    for task_info in all_tasks:
        dataset_name, model_name, alg_name, _, seed, _, _, _ = task_info         
        chk_path = f"checkpoints/run_{dataset_name}_{model_name}_{alg_name}_{seed}.pkl"
        if not os.path.exists(chk_path):
            tasks_to_run.append(task_info)
    
    # multi-run execution using Parallel processes      
    print(f"Total experiment matrix setup: {len(all_tasks)} runs.")
    print(f"Remaining tasks to evaluate: {len(tasks_to_run)} runs.")

    if len(tasks_to_run) > 0:
        print("\nStarting parallel experiment runs")
        Parallel(n_jobs = -2, verbose = 10)(
            delayed(run_single_task)(
                task_tuple=(dataset_name, model_name, alg_name, alg_function, seed, task),
                data=dataset_cache[dataset_id]["data"],
                evaluator=dataset_cache[dataset_id]["evaluations"][model_name]["evaluator"],
                ref_point=dataset_cache[dataset_id]["evaluations"][model_name]["ref_point"],
                extreme_1=dataset_cache[dataset_id]["evaluations"][model_name]["extreme_1"],
                extreme_2=dataset_cache[dataset_id]["evaluations"][model_name]["extreme_2"],
                param_dict=param_dict, 
            )
            for dataset_name, model_name, alg_name, alg_function, seed, task, dataset_id, param_dict in tasks_to_run
        )
    else:
        print("\nAll tasks completed")