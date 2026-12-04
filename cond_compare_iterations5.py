import sys
sys.path.append('/home/hsw967/Programming/Hannahs-CEBRAs')
sys.path.append('/home/hsw967/Programming/Hannahs-CEBRAs/scripts')
sys.path.append('/Users/Hannah/Programming/Hannahs-CEBRAs')

import numpy as np
import pandas as pd
import torch
import random
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score
from scipy import stats
from datetime import datetime
from cebra import CEBRA
from hold_out import hold_out
from CSUS_score5 import CSUS_score5
from scripts.cond_trial_utils import split_and_pack_trials, pack
import gc

#decodes conditioning in envB using envA.
#Outputs percent correct in envA after being trained in env A(based on a 75/25 split)
#Outputs percent correct in envB using the model trained in envA
#does not make figures
#use to run a bunch of times
# Example usage:
# traceA1An_An, traceAnB1_An, traceA1An_A1, traceAnB1_B1, CSUSAn, CSUSA1, CSUSB1 are to be defined or loaded before calling this function.
# results = pos_compare_iterations(traceA1An_An, traceAnB1_An, traceA1An_A1, traceAnB1_B1, CSUSAn, CSUSA1, CSUSB1)
# print(results)
#     results = pos_compare_iterations(traceA1An_An, traceAnB1_An, traceA1An_A1, traceAnB1_B1, CSUSAn, CSUSA1, CSUSB1, args.iterations, args.parameter_set_name)



def _task_embedding(model, packed):
    z = model.transform(packed[0])
    return np.concatenate([z[i:i + 10] for i in range(5, len(z), 20)])


def fit_and_transform(cebra_model, train, test, external):
    cebra_model.fit(train[0], train[1])
    return (_task_embedding(cebra_model, train),
            _task_embedding(cebra_model, test),
            _task_embedding(cebra_model, external))


def fit_shuffled_and_transform(cebra_model, train, test, external):
    """Fit an independent CEBRA model on shuffled labels for the null control."""
    shuffled_model = CEBRA(**cebra_model.get_params())
    shuffled_model.fit(train[0], train[1])
    return (_task_embedding(shuffled_model, train),
            _task_embedding(shuffled_model, test),
            _task_embedding(shuffled_model, external))


def evaluate_transformed(train_transformed, test_transformed, test_external_transformed, pos_train, pos_test, test_pos):
    return CSUS_score5(train_transformed, test_transformed, pos_train, pos_test), CSUS_score5(train_transformed, test_external_transformed, pos_train, test_pos)


def generate_headers():
    prefixes = ["A1An_held_out", "A1", "B1An_held_out", "B1", "SHUFF_A1An_held_out", "SHUFF_A1", "SHUFF_B1An_held_out", "SHUFF_B1"]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    headers = []

    for prefix in prefixes:
        for metric in metrics:
            headers.append(f"{prefix}_{metric}")

    return ','.join(headers)

def cond_compare_iterations5(traceA1An_An, traceAnB1_An, traceA1An_A1, traceAnB1_B1, CSUSAn, CSUSA1, CSUSB1, dimensions, iterations, parameter_set):

    learning_rate = parameter_set["learning_rate"]
    min_temperature = parameter_set["min_temperature"]
    max_iterations = parameter_set["max_iterations"]
    distance = parameter_set["distance"]
    temp_mode = parameter_set["temp_mode"]

    output_dimension = dimensions

    if temp_mode == 'auto':
        cebra_model = CEBRA(model_architecture='offset10-model',
                            batch_size=512,
                            learning_rate=learning_rate,
                            min_temperature=min_temperature,
                            output_dimension=3,
                            max_iterations=max_iterations,
                            distance=distance,
                            conditional='time_delta',
                            device='cuda_if_available',
                            num_hidden_units=32,
                            time_offsets=1,
                            verbose=False)

    if temp_mode == 'constant':
            cebra_model = CEBRA(model_architecture='offset10-model',
                            batch_size=512,
                            learning_rate=learning_rate,
                            temperature_mode=temp_mode,
                            temperature=min_temperature,
                            output_dimension=3,
                            max_iterations=max_iterations,
                            distance=distance,
                            conditional='time_delta',
                            device='cuda_if_available',
                            num_hidden_units=32,
                            time_offsets=1,
                            verbose=False)


    results = np.zeros((iterations, 40))  # Each iteration results in 8 outputs

    min_length = (len(CSUSAn))
    if min_length % 10 == 9:
        CSUSAn = CSUSAn[9:]
        traceA1An_An = traceA1An_An[9:]
        traceAnB1_An = traceAnB1_An[9:]

    min_length = (len(CSUSB1))
    if min_length % 10 == 9:
        CSUSB1 = CSUSB1[9:]
        traceAnB1_B1 = traceAnB1_B1[9:]

    try:
        for i in range(iterations):

            train_A, test_A = split_and_pack_trials(traceA1An_An, CSUSAn, bins=5)
            train_B, test_B = split_and_pack_trials(traceAnB1_An, CSUSAn, bins=5)
            external_A = pack(traceA1An_A1.reshape(-1, 10, traceA1An_A1.shape[1]),
                              CSUSA1.reshape(-1, 10))
            external_B = pack(traceAnB1_B1.reshape(-1, 10, traceAnB1_B1.shape[1]),
                              CSUSB1.reshape(-1, 10))
            CSUSAn_train, CSUSAn_test = train_A[2], test_A[2]

            indices = np.random.permutation(CSUSAn.shape[0])

            CSUSAn_shuffled = CSUSAn[indices]
            n_train_task = len(CSUSAn_train)
            CSUSAn_train_shuffled = CSUSAn_shuffled[:n_train_task]
            CSUSAn_test_shuffled = CSUSAn_shuffled[n_train_task:]


            A1_transformed = fit_and_transform(cebra_model, train_A, test_A, external_A)
            regular_A1 = evaluate_transformed(*A1_transformed, CSUSAn_train, CSUSAn_test, CSUSA1)

            B1_transformed = fit_and_transform(cebra_model, train_B, test_B, external_B)
            regular_B1 = evaluate_transformed(*B1_transformed, CSUSAn_train, CSUSAn_test, CSUSB1)

            train_A_shuffled = (train_A[0], train_A[1].copy(), train_A[2])
            train_A_shuffled = (train_A_shuffled[0], train_A_shuffled[1], train_A_shuffled[2])
            train_A_shuffled[1][5::20] = train_A_shuffled[1][5::20]
            # Shuffle only task labels; padding remains the inter-trial label 0.
            shuffled_task = CSUSAn_train_shuffled.copy()
            train_A_shuffled[1][np.concatenate([np.arange(i + 5, i + 15) for i in range(0, len(train_A_shuffled[1]), 20)])] = shuffled_task
            shuffled_A1_transformed = fit_shuffled_and_transform(cebra_model, train_A_shuffled, test_A, external_A)
            shuffled_A1 = evaluate_transformed(
                *shuffled_A1_transformed, CSUSAn_train_shuffled,
                CSUSAn_test_shuffled, CSUSA1)
            shuffled_B1_transformed = fit_shuffled_and_transform(cebra_model, train_A_shuffled, test_B, external_B)
            shuffled_B1 = evaluate_transformed(
                *shuffled_B1_transformed, CSUSAn_train_shuffled,
                CSUSAn_test_shuffled, CSUSB1)

            # Flatten results into a single row per iteration
            results[i] = np.concatenate((np.ravel(regular_A1), np.ravel(regular_B1), np.ravel(shuffled_A1), np.ravel(shuffled_B1)))

            print(results)

        # Save the results to a CSV file with the current date and time in the filename
        current_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        filename = f"cond5_lr{learning_rate}_mt{min_temperature}_mi{max_iterations}_d{distance}_mode{temp_mode}_{current_time}.csv"
        header = generate_headers()
        np.savetxt(filename, results, delimiter=',', header=header, comments='', fmt='%.3f')  # Adjust precision as needed
        print(f"Results saved to {filename}")
    except Exception as e:
        print(f"An error occurred: {e}")
    return results
