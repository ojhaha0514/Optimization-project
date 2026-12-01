"""Report v2: exact gradient and ES on the larger stepsizes used for the EB estimators (same train() as
exp_nn_wide_train.py, results added to results_nn_wide_train.json under new keys)."""
import json, numpy as np
import exp_nn_wide_train as ew

out = json.load(open("results_nn_wide_train.json"))
for method in ("gd", "es"):
    for eta in (4.8, 9.6, 19.2):
        key = "%s|eta=%g|w=0|N=16384" % (method, eta)
        if key in out:
            continue
        out[key] = ew.train(method, eta, 0.0, 16384)
        print(key, "loss at steps 0,10,..,50:", np.array2string(np.array(out[key][::5]), precision=4), flush=True)
        json.dump(out, open("results_nn_wide_train.json", "w"))
