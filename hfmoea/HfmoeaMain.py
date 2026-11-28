from numpy import genfromtxt
from comp_exp.ResultsTracking import update_results_file
from hfmoea.FilterMethods import *
from hfmoea.HfmoeaUtils import *
import pandas as pd
import numpy as np
from time import process_time

from utils.GraphUtils import AlgoNames
from utils.ModelParameters import ModelParams

DATA_PATH = '../data'


def run_hfmoea(mp: ModelParams, num_trials, num_iters=20, pop_size=100, mutation_param=6, topk=10, comp_exp=False):
    data_set_name = mp.data_set.name
    X_train = mp.data_set.X_train.values
    X_test = mp.data_set.X_test.values
    y_train = mp.data_set.y_train
    y_test = mp.data_set.y_test

    print(f"HFMOEA: preprocessing Data-set {data_set_name}")
    start = process_time()
    sol = []
    # print("MI")
    sol.append(MI(X_train, y_train))
    # print("SCC")
    sol.append(SCC(X_train, y_train))
    # print("Relief")
    sol.append(Relief(X_train, y_train))
    # print("PCC")
    sol.append(PCC(X_train, y_train))
    # print("Chi sq")
    sol.append(chi_square(X_train, y_train))
    # print("Info gain")
    sol.append(info_gain(X_train, y_train))
    # print("MAD")
    sol.append(MAD(X_train, y_train))
    # print("Dispersion")
    sol.append(Dispersion_ratio(X_train, y_train))
    # print("Fs sim")
    sol.append(feature_selection_sim(X_train, y_train))
    # print("Fisher")
    sol.append(Fisher_score(X_train, y_train))

    feat_slxn_time = process_time() - start
    # print(f"HFMOEA: time taken for feature selection: {feat_slxn_time}")
    all_pfs = []
    for trial in range(num_trials):
        start_time = process_time()
        init_size = len(sol)
        initial_chromosome = np.zeros(shape=(pop_size, X_train.shape[1]))
        for i in range(len(sol)):
            initial_chromosome[i, np.where(sol[i].ranks <= topk)[0]] = 1

        rand_size = pop_size - init_size
        rand_sol = np.random.randint(low=0, high=2, size=(rand_size, X_train.shape[1]))
        initial_chromosome[init_size:, :] = rand_sol

        num_features = X_train.shape[1]
        num_mutations = int(pop_size * num_features * mutation_param / 100)
        solution = initial_chromosome

        gen_no = 0
        print(f"HFMOEA: Trial {trial + 1} on Data-set {data_set_name}")
        while gen_no < num_iters:
            # print(f"HFMOEA on {data_set_name} Trial {trial + 1}, Iteration {gen_no + 1}")
            function1_values = function1(np.array(solution), X_train, y_train, X_test, y_test).tolist()
            function2_values = [function2(solution[i]) for i in range(0, pop_size)]
            non_dominated_sorted_solution = fast_non_dominated_sort(function1_values[:], function2_values[:])
            crowding_distance_values = []
            for i in range(0, len(non_dominated_sorted_solution)):
                crowding_distance_values.append(
                    crowding_distance(function1_values[:], function2_values[:], non_dominated_sorted_solution[i][:]))

            #Generating offsprings
            solution2 = crossover(np.array(solution), offspring_size=(pop_size, num_features))
            solution2 = mutation(solution2, num_mutations=num_mutations)
            solution2 = check_sol(solution2)
            function1_values2 = function1(solution2, X_train, y_train, X_test,
                                          y_test).tolist()  #[function1(solution2[i])for i in range(0,2*pop_size)]
            function2_values2 = [function2(solution2[i]) for i in range(0, pop_size)]
            non_dominated_sorted_solution2 = fast_non_dominated_sort(function1_values2[:], function2_values2[:])
            crowding_distance_values2 = []
            for i in range(0, len(non_dominated_sorted_solution2)):
                crowding_distance_values2.append(
                    crowding_distance(function1_values2[:], function2_values2[:], non_dominated_sorted_solution2[i][:]))
            new_solution = []
            for i in range(0, len(non_dominated_sorted_solution2)):
                non_dominated_sorted_solution2_1 = [
                    index_of(non_dominated_sorted_solution2[i][j], non_dominated_sorted_solution2[i]) for j in
                    range(0, len(non_dominated_sorted_solution2[i]))]
                front22 = sort_by_values(non_dominated_sorted_solution2_1[:], crowding_distance_values2[i][:])
                front = [non_dominated_sorted_solution2[i][front22[j]] for j in
                         range(0, len(non_dominated_sorted_solution2[i]))]
                front.reverse()
                for value in front:
                    new_solution.append(value)
                    if (len(new_solution) == pop_size):
                        break
                if (len(new_solution) == pop_size):
                    break
            solution = [solution2[i] for i in new_solution]
            gen_no = gen_no + 1

        func1 = [i for i in function1_values]
        func2 = [j * -1 for j in function2_values]

        front_f = fast_non_dominated_sort(function1_values, function2_values)
        df = np.concatenate((np.expand_dims(np.asarray(func1), 1), np.expand_dims(np.asarray(func2), 1)), axis=1)

        df = df[df[:, 1].argsort()]
        feat_unique = np.unique(df[:, 1])

        pareto = np.array([0, 1])
        pareto = np.expand_dims(pareto, axis=0)
        thresh = 0.0
        for f in feat_unique:
            acc_li = []
            for i in range(df.shape[0]):
                if df[i, 1] == f:
                    acc_li.append(df[i, 0])
            max_acc = max(acc_li)
            if max_acc > thresh:
                kk = np.expand_dims(np.asarray([max_acc, f]), axis=0)
                pareto = np.concatenate((pareto, kk), axis=0)
                thresh = max_acc

        pareto = np.delete(pareto, 0, 0)
        total_time = process_time() - start_time + feat_slxn_time
        if comp_exp:
            update_results_file(mp.data_set.name, AlgoNames.HFMOEA.name, pareto, mp.data_set.total_features,
                                total_time)
        all_pfs.append(pareto)

    return all_pfs
