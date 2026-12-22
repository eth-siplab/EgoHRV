import json
import numpy as np
import os
import pandas as pd
import yaml


def main():
    splits = ['train', 'val', 'test']
    train_size = 0.90  # 85% of training set as training and rest as validation
    path_base = '/local/data/shared/EgoExo4D/'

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
    with open(path_base + '/annotations/proficiency_demonstrator_train.json', 'r') as f:
        train_splits_official = json.load(f)['annotations']
    with open(path_base + '/annotations/proficiency_demonstrator_val.json', 'r') as f:
        val_splits_official = json.load(f)['annotations']
    labels_dict = {'Novice': 0, 'Early Expert': 1, 'Intermediate Expert': 2, 'Late Expert': 3}

    with open(path_base + '/takes.json', 'r') as f:
        takes = json.load(f)
    takes_new = {f['take_name']: f for f in takes}

    n_train = int(train_size*len(train_splits_official))
    split_files = {'train': train_splits_official[:n_train],
                   'val': train_splits_official[n_train:],
                   'test': val_splits_official}

    counter_256 = 0
    counter_all = 0
    counter_soccer = 0
    counter_total = 0
    for split in splits:
        paths_all = {'ego': [], 'exo': [], 'egoexo': []}
        labels_all = {'ego': [], 'exo': [], 'egoexo': []}
        counter_no_takes = 0
        counter_256_split = 0
        counter_no_et = 0
        for take in split_files[split]:
            take_name = take['video_paths']['ego'].split('/')[1]
            counter_total += 1
            if (take_name in os.listdir(path_base + '/takes')) and (take_name not in exclusion_list):
                hrs = np.load(f'/local/home/bdemirel/Projects/egoPPG/predicted_hrs/PhysNetSA/egoexo4d/{take_name}_hrs.npy')
                if hrs.shape[0] < 256:
                    print(f'Take {take_name} has less than 256 frames')
                    counter_256 += 1
                    counter_256_split += 1
                    counter_all += 1
                    continue
                label = labels_dict[take['proficiency_score']]
                aria_name = take['video_paths']['ego'].split('/')[3][:-10]
                if (f'{aria_name}_211-1.mp4' not in
                        os.listdir(path_base + f'/takes/{take_name}/frame_aligned_videos/downscaled/448')):
                    print(f'No eye-tracking video found for {take_name}')
                    counter_no_et += 1

                if take['scenario_name'] == 'Soccer':
                    counter_soccer += 1

                paths_all['ego'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['ego'].split('/')[3]}")

                paths_all['exo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo1'].split('/')[3]}")
                paths_all['exo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo2'].split('/')[3]}")
                paths_all['exo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo3'].split('/')[3]}")
                paths_all['exo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo4'].split('/')[3]}")

                paths_all['egoexo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['ego'].split('/')[3]}")
                paths_all['egoexo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo1'].split('/')[3]}")
                paths_all['egoexo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo2'].split('/')[3]}")
                paths_all['egoexo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo3'].split('/')[3]}")
                paths_all['egoexo'].append(path_base + f"/takes/{take_name}/frame_aligned_videos/downscaled/448/{take['video_paths']['exo4'].split('/')[3]}")

                labels_all['ego'].append(label)
                labels_all['exo'].extend([label] * 4)
                labels_all['egoexo'].extend([label] * 5)
            else:
                print(f'Take {take_name} not found in directory')
                # if take_name not in exclusion_list:
                counter_no_takes += 1
                counter_all += 1
        print(f'Number of takes not found for split {split}: {counter_no_takes}')
        print(f'Number of takes with less than 256 frames for split {split}: {counter_256_split}')
        print(f'Number of takes without eye-tracking video for split {split}: {counter_no_et}')
        for modality in ['ego', 'exo', 'egoexo']:
            df_split = pd.DataFrame(np.asarray([paths_all[modality], labels_all[modality]]).transpose(),
                                    columns=['paths', 'labels'])
            df_split.to_csv(f'/local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d/{modality}/splits/{split}.csv',
                            index=False, header=False, sep=' ')
        print('Finished split', split)
    print(f'\nNumber of takes with less than 256 frames: {counter_256}')
    print(f'Number of takes excluded: {counter_all}')
    print(f'Number of total takes: {counter_total}')
    print(f'Number of takes with Soccer scenario: {counter_soccer}')


if __name__ == '__main__':
    main()

"""demonstrator = {'train': [], 'val': [], 'test': []}
    for uid in splits_json['take_uid_to_benchmark'].keys():
        if 'proficiency_demonstrator' in splits_json['take_uid_to_benchmark'][uid]:
            if uid in splits_json['take_uid_to_split']:
                split = splits_json['take_uid_to_split'][uid]
                demonstrator[split].append(uid)

    labels_dict = {'Novice': 0, 'Early Expert': 1, 'Intermediate Expert': 2, 'Late Expert': 3}
    for split in splits:
        paths_all = []
        labels_all = []
        for uid in demonstrator[split]:
            take_name = uid_takes_mapping[uid]
            label = labels_dict[splits_json['take_uid_to_benchmark'][uid]['proficiency_demonstrator']]
            paths_all.append(path_base + f'/videos/{take_name}.mp4')
            labels_all.append(label)

        df_split = pd.DataFrame(np.asarray([paths_all, labels_all]).transpose(), columns=['paths', 'labels'])
        if split == 'val':
            df_split.to_csv(path_base + f'/splits/{split}.csv', index=False, header=False, sep=' ')
        else:
            df_split.to_csv(path_base + f'/splits/{split}.csv', index=False, header=False, sep=' ')
        print('Finished split', split)"""