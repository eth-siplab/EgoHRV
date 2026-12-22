import numpy as np
import os
import json
import pandas as pd

path_base = '/local/home/bjbraun/Datasets/OriginalData/EgoExo4D'

# Fixed parameters
exclusion_list = [
    'sfu_basketball_04_38', 'sfu_basketball_10_28', 'iiith_cooking_56_2', 'uniandes_dance_016_46',
    'sfu_basketball_01_32', 'sfu_basketball_08_40', 'uniandes_bouldering_026_37',
    'uniandes_bouldering_029_76', 'uniandes_bouldering_032_56', 'sfu_basketball_05_18',
    'uniandes_bouldering_036_49',
    'uniandes_bouldering_027_28', 'uniandes_bouldering_027_51', 'uniandes_bouldering_026_94',
    'uniandes_bouldering_035_101', 'uniandes_bouldering_027_25', 'uniandes_bouldering_027_65',
    'uniandes_bouldering_029_74', 'uniandes_bouldering_027_55', 'uniandes_bouldering_036_39',
    'uniandes_bouldering_027_80', 'uniandes_bouldering_023_69', 'uniandes_bouldering_023_72'
]

test_files = pd.read_csv('/local/home/bjbraun/Projects/TimeSformer/egoexo4d/ego/splits/test.csv', header=None, sep=' ')
with open('/local/home/bjbraun/Datasets/OriginalData/EgoExo4D/annotations/proficiency_demonstrator_train.json', 'r') as f:
    train_splits_official = json.load(f)['annotations']
with open('/local/home/bjbraun/Datasets/OriginalData/EgoExo4D/annotations/proficiency_demonstrator_val.json', 'r') as f:
    val_splits_official = json.load(f)['annotations']
label_dict = {'Novice': 0, 'Early Expert': 1, 'Intermediate Expert': 2, 'Late Expert': 3}

results_train = []
for take in train_splits_official:
    take_name = take['video_paths']['ego'].split('/')[1]
    if (take_name in os.listdir(path_base + '/takes')) and (take_name not in exclusion_list):
        hrs = np.load(f'/local/home/bjbraun/Projects/egoPPG/predicted_hrs/egoexo4d/{take_name}_hrs.npy')
        if hrs.shape[0] < 256:
            continue
        results_train.append([take['scenario_name'], label_dict[take['proficiency_score']]])
results_val = []
for take in val_splits_official:
    take_name = take['video_paths']['ego'].split('/')[1]
    if (take_name in os.listdir(path_base + '/takes')) and (take_name not in exclusion_list):
        hrs = np.load(f'/local/home/bjbraun/Projects/egoPPG/predicted_hrs/egoexo4d/{take_name}_hrs.npy')
        if hrs.shape[0] < 256:
            continue
        results_val.append([take['scenario_name'], label_dict[take['proficiency_score']]])

results_train = np.asarray(results_train)
results_val = np.asarray(results_val)


counter_0_overall = np.where(results_train[:, 1] == '0')[0].shape[0]
counter_1_overall = np.where(results_train[:, 1] == '1')[0].shape[0]
counter_2_overall = np.where(results_train[:, 1] == '2')[0].shape[0]
counter_3_overall = np.where(results_train[:, 1] == '3')[0].shape[0]
majority_class = str(np.argmax([counter_0_overall, counter_1_overall, counter_2_overall, counter_3_overall]))

for activity in ['Basketball', 'Cooking', 'Dance', 'Music', 'Rock Climbing', 'Soccer']:
    results_temp = results_val[np.where(results_val[:, 0] == activity)[0]]
    counter = np.where(results_temp[:, 1] == majority_class)[0].shape[0]
    print(f"{activity} majority class accuracy: {counter / results_temp.shape[0]}")
    # counter0 = np.where(results_temp[:, 1] == '0')[0].shape[0]
    # counter1 = np.where(results_temp[:, 1] == '1')[0].shape[0]
    # counter2 = np.where(results_temp[:, 1] == '2')[0].shape[0]
    # counter3 = np.where(results_temp[:, 1] == '3')[0].shape[0]
    # print(f"{activity} majority class accuracy: {max(counter0, counter1, counter2, counter3) / results_temp.shape[0]}")
    # print(f"Number of samples in test set: {results_temp.shape[0]}")

counter_overall = np.where(results_val[:, 1] == majority_class)[0].shape[0]
print(f'Top-1 accuracy overall: {counter_overall / results_val.shape[0]}')



# Test for topk_errors
"""
f = {}
results = []
for take in val_splits_official:
    f[take['video_paths']['ego'].split('/')[1]] = take

top_max_k_correct = np.load('/local/home/bjbraun/top_k.npy')
results = []
for i in range(top_max_k_correct.shape[1]):
    results.append([f[test_files[0][i].split('/')[7]]['scenario_name'], top_max_k_correct[0, i]])
results = np.asarray(results)
for activity in ['Basketball', 'Cooking', 'Dance', 'Music', 'Rock Climbing', 'Soccer']:
    results_temp = results[np.where(results[:, 0] == activity)[0]]
    counter_array = np.where(results_temp[:, 1] == 'True', 1, 0)
    print(f"{activity} accuracy: {np.sum(counter_array) / results_temp.shape[0]}")
    print(f"Number of samples in test set: {results_temp.shape[0]}")"""

