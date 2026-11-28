from hfmoea.HfmoeaMain import run_hfmoea
from run.DefaultParams import *
from utils.GraphUtils import AlgoNames
from utils.PathUtils import save_other_moeas

if __name__ == "__main__":
    num_trials = 3
    num_iters = 20
    alias = None

    for data_set_name in real_datasets:
        mp = default_model_params.update_data_set(data_set_name)
        fronts = run_hfmoea(mp, num_trials, num_iters=num_iters)
        for i, front in enumerate(fronts):
            save_other_moeas(front, AlgoNames.HFMOEA.name, data_set_name, run_number=i, num_iters=num_iters, alias=alias)
