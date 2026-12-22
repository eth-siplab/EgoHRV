import numpy as np
import os
import json
import pandas as pd

from scipy.special import softmax

data_path = '/local/home/bdemirel/Projects/HRV_ego/egoexo4d'

# ego_predictions_path = '/local/home/bdemirel/Projects/HRV_ego/egoexo4d/egoexo_hrv'
# exo_predictions_path = '/local/home/bdemirel/Projects/HRV_ego/egoexo4d/egoexo_hrv'
print(13501 % 16)

# ego_pred = np.load(data_path + '/ego/TimeSformer_divST_16x16_448_ego_4gpus/results/predictions.npy')
# ego_pred = np.load(data_path + '/ego/TimeSformer_divST_16x16_448_ego_4gpus_hr/results/predictions.npy')
ego_pred = np.load(data_path + '/ego_hrv/TimeSformer_divST_16x16_448_ego_4gpus/results/predictions.npy')
# exo_pred = np.load(data_path + '/exo/TimeSformer_divST_16x16_448_exo_4gpus/results/predictions.npy')
# exo_pred = np.load(data_path + '/exo/TimeSformer_divST_16x16_448_exo_4gpus_hr/results/predictions.npy')
exo_pred = np.load(data_path + '/exohrv/TimeSformer_divST_16x16_448_ego_4gpus/results/predictions.npy')

takes_results = {}
takes_labels = {}

# Get softmax predictions for Ego
ego_test_files = pd.read_csv('/local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d/ego/splits/test.csv', header=None, sep=' ')
for i, row in ego_test_files.iterrows():
    take_name = row[0].split('/')[-5]
    takes_results[take_name] = [softmax(ego_pred[i])]
    takes_labels[take_name] = row[1]

# Get softmax predictions for Exo
exo_test_files = pd.read_csv('/local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d/exo/splits/test.csv', header=None, sep=' ')
for i, row in exo_test_files.iterrows():
    take_name = row[0].split('/')[-5]
    takes_results[take_name].append(softmax(exo_pred[i]))

# Get annotations
with open('/local/data/shared/EgoExo4D/annotations/proficiency_demonstrator_val.json', 'r') as f:
    val_splits_official = json.load(f)['annotations']
annotations = {}
for take in val_splits_official:
    annotations[take['video_paths']['ego'].split('/')[1]] = take

# Get results ordered by scenario
# TWO WAYS, EITHER MEAN OF (MEAN OF EGO, MEAN OF EXO) OR MEAN OF ALL PREDICTIONS
results_final = []
for take_name in takes_results.keys():
    results_temp = np.asarray(takes_results[take_name])
    results_ego = results_temp[0]
    results_exo = np.mean(results_temp[1:], axis=0)
    results = np.mean([results_ego, results_exo], axis=0)
    # results = results_exo
    bool_temp = np.argmax(results) == int(takes_labels[take_name])
    results_final.append([annotations[take_name]['scenario_name'], int(bool_temp)])

# Calculate accuracy for each scenario
results_final = np.asarray(results_final)
for activity in ['Basketball', 'Cooking', 'Dance', 'Music', 'Rock Climbing', 'Soccer']:
    results_temp = np.asarray(results_final[np.where(results_final[:, 0] == activity)[0]])
    accuracy = np.sum(results_temp[:, 1].astype(int)) / results_temp.shape[0]  # Convert to int if necessary
    print(f"{activity} accuracy: {accuracy}")
    print(f"Number of samples in test set: {results_temp.shape[0]}")


print(f'Top-1 accuracy overall: {np.sum(results_final[:, 1].astype(int)) / results_final.shape[0]}')

