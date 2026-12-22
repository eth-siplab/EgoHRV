import numpy as np
import os
import pandas as pd

from functools import partial
from multiprocessing import Pool


def mp_folders(folder, labels_official, path_cleaned, path_videos, split):
    paths_all_temp = []
    labels_all_temp = []
    videos = os.listdir(path_cleaned + f'/{split}/{folder}')
    for video in videos:
        # video = "k400/videos/train/walking the dog/vZZ9sW4VJOo_000062_000072.mp4"
        video_base = video.split('/')[-1][:11]
        if video_base in list(labels_official[0]):
            label = int(labels_official[labels_official[0] == video_base][1].values[0])
            paths_all_temp.append(path_videos + f'/{split}_256/{video}')
            labels_all_temp.append(label)
    return paths_all_temp, labels_all_temp


# Create cv split files for TimeSformer and consider the correct videos which were
# replaced with the "arrange_by_classes.py" script in the "kinetics-dataset" folder
# Labels have to be integers
def main():
    path_videos = '/data/bjbraun/Datasets/OriginalData/kinetics-dataset/k400'
    path_cleaned = '/data/bjbraun/Datasets/OriginalData/kinetics-dataset/k400/videos'
    # splits = ['val', 'train', 'test']
    # splits = ['val', 'train']
    splits = ['train']
    labels_dict = {}
    counter_labels = 0
    for split in splits:
        folders = os.listdir(path_cleaned + f'/{split}')
        labels_official = pd.read_csv(path_videos + f'/annotations/{split}_kinetics_official.csv', header=None, sep=' ')
        paths_all = []
        labels_all = []
        # for folder in folders:
        # videos = os.listdir(path_cleaned + f'/{split}/{folder}')
        """for video in videos:
        # video = "k400/videos/train/walking the dog/vZZ9sW4VJOo_000062_000072.mp4"
            video_base = video.split('/')[-1][:11]
            if video_base in list(labels_official[0]):
                label = int(labels_official[labels_official[0] == video_base][1].values[0])
                paths_all.append(path_videos + f'/{split}_256/{video}')
                labels_all.append(label)"""
        mp_folders_partial = partial(mp_folders, labels_official=labels_official, path_cleaned=path_cleaned,
                                     path_videos=path_videos, split=split)
        p = Pool(processes=100)
        results = p.map(mp_folders_partial, folders)
        p.close()
        for result in results:
            paths_all.extend(result[0])
            labels_all.extend(result[1])

        df_split = pd.DataFrame(np.asarray([paths_all, labels_all]).transpose(), columns=['paths', 'labels'])
        if split == 'val':
            df_split.to_csv(path_videos + f'/splits_former/test.csv', index=False, header=False, sep=' ')
        else:
            df_split.to_csv(path_videos + f'/splits_former/{split}.csv', index=False, header=False, sep=' ')
        print('Finished split', split)


if __name__ == '__main__':
    main()
