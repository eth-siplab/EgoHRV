# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

import os
import random
import torch
import torch.utils.data
import numpy as np
from fvcore.common.file_io import PathManager

import timesformer.utils.logging as logging

from . import decoder as decoder
from . import utils as utils
from . import video_container as container
from .build import DATASET_REGISTRY
from .bp_features import load_take_features, take_name as bp_take_name
from .hrv_features import load_hrv_tokens
logger = logging.get_logger(__name__)


from scipy.interpolate import CubicSpline
def resample(data, new_len, interp_type):
    if interp_type == 'linear':  # same as sample
        interp_data = np.interp(np.linspace(0, data.shape[0] - 1, new_len), np.arange(data.shape[0]), data)
    elif interp_type == 'cubic':
        spl = CubicSpline(np.arange(data.shape[0]), data)
        interp_data = spl(np.linspace(0, data.shape[0] - 1, new_len))
    else:
        raise ValueError(f'Interpolation type {interp_type} not supported.')
    return interp_data


def resample_signal(signal, new_len, interp_type):
    if not isinstance(signal, np.ndarray):
        signal = np.asarray(signal)
    if new_len == signal.shape[0]:
        return signal
    else:
        if len(signal.shape) == 1:
            interp_signal = resample(signal, new_len, interp_type)
        else:
            interp_signal = np.zeros((new_len, signal.shape[1]))
            for i in range(signal.shape[1]):
                interp_signal[:, i] = resample(signal[:, i], new_len, interp_type)
        return interp_signal


@DATASET_REGISTRY.register()
class Egoexo4d(torch.utils.data.Dataset):
    """
    EgoExo4D video loader. Construct the EgoExo4D video loader, then sample
    clips from the videos. For training and validation, a single clip is
    randomly sampled from every video with random cropping, scaling, and
    flipping. For testing, multiple clips are uniformaly sampled from every
    video with uniform cropping. For uniform cropping, we take the left, center,
    and right crop if the width is larger than height, or take top, center, and
    bottom crop if the height is larger than the width.
    """

    def __init__(self, cfg, mode, num_retries=10):
        """
        Construct the EgoExo4D video loader with a given csv file. The format of
        the csv file is:
        ```
        path_to_video_1 label_1
        path_to_video_2 label_2
        ...
        path_to_video_N label_N
        ```
        Args:
            cfg (CfgNode): configs.
            mode (string): Options includes `train`, `val`, or `test` mode.
                For the train and val mode, the data loader will take data
                from the train or val set, and sample one clip per video.
                For the test mode, the data loader will take data from test set,
                and sample multiple clips per video.
            num_retries (int): number of retries.
        """
        # Only support train, val, and test mode.
        assert mode in [
            "train",
            "val",
            "test",
        ], "Split '{}' not supported for EgoExo4D".format(mode)
        self.mode = mode
        self.cfg = cfg
        if getattr(cfg.DATA, "USE_BP_HRV", False):
            if not (cfg.DATA.USE_BP and cfg.DATA.USE_HRV) or cfg.DATA.USE_PHYS:
                raise ValueError("USE_BP_HRV requires USE_BP=True, USE_HRV=True, USE_PHYS=False")
        elif cfg.DATA.USE_BP and (cfg.DATA.USE_HRV or cfg.DATA.USE_PHYS):
            raise ValueError("Joint BP/HRV requires explicit USE_BP_HRV=True")

        self._video_meta = {}
        self._num_retries = num_retries
        # For training or validation mode, one single clip is sampled from every
        # video. For testing, NUM_ENSEMBLE_VIEWS clips are sampled from every
        # video. For every clip, NUM_SPATIAL_CROPS is cropped spatially from
        # the frames.
        if self.mode in ["train", "val"]:
            self._num_clips = 1
        elif self.mode in ["test"]:
            self._num_clips = (
                cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS
            )

        logger.info("Constructing EgoExo4D {}...".format(mode))
        self._construct_loader()

    def _construct_loader(self):
        """
        Construct the video loader.
        """
        path_to_file = os.path.join(
            self.cfg.DATA.PATH_TO_DATA_DIR, "{}.csv".format(self.mode)
        )
        assert PathManager.exists(path_to_file), "{} dir not found".format(
            path_to_file
        )

        self._path_to_videos = []
        self._labels = []
        self._spatial_temporal_idx = []
        self._hrs = []
        self._hrvs = []
        self._rrs = []
        self._bps = []
        bp_cache = {}
        hrv_cache = {}
        with PathManager.open(path_to_file, "r") as f:
            for clip_idx, path_label in enumerate(f.read().splitlines()):
                assert (
                    len(path_label.split(self.cfg.DATA.PATH_LABEL_SEPARATOR))
                    == 2
                )
                path, label = path_label.split(
                    self.cfg.DATA.PATH_LABEL_SEPARATOR
                )
                take_name = bp_take_name(path) if self.cfg.DATA.USE_BP else path.split('/')[-5]
                if self.cfg.DATA.USE_BP and take_name not in bp_cache:
                    bp_cache[take_name] = load_take_features(
                        self.cfg.DATA.BP_FEATURE_DIR, take_name,
                        self.cfg.DATA.BP_FEATURE_BANK, self.cfg.DATA.BP_MODEL)
                    if len(bp_cache[take_name]) != self.cfg.DATA.BP_FEATURE_DIM:
                        raise ValueError("BP_FEATURE_DIM does not match BP_FEATURE_BANK")
                if getattr(self.cfg.DATA, "USE_BP_HRV", False) and take_name not in hrv_cache:
                    hrv_cache[take_name] = load_hrv_tokens(self.cfg.DATA.HRV_FEATURE_DIR, take_name)
                for idx in range(self._num_clips):
                    self._path_to_videos.append(
                        os.path.join(self.cfg.DATA.PATH_PREFIX, path)
                    )
                    self._labels.append(int(label))
                    # self._hrs.append(np.load(f'/data/bjbraun/Projects/egoPPG/predicted_hrs/egoPPG/egoexo4d/{take_name}_hrs.npy'))

                    # self._hrs.append(np.load(f'/local/home/bjbraun/Projects/egoPPG/predicted_hrs/egoPPG/egoexo4d/{take_name}_hrs.npy'))
                    if self.cfg.DATA.USE_BP:
                        self._bps.append(bp_cache[take_name])
                    else:
                        self._hrs.append(np.load(f'/local/home/bdemirel/Projects/HRV_ego/predicted_hrs/egoPPG/egoexo4d/{take_name}_hrs.npy'))
                    #
                    if getattr(self.cfg.DATA, "USE_BP_HRV", False):
                        self._hrvs.append(hrv_cache[take_name])
                    elif not self.cfg.DATA.USE_BP:
                        self._hrvs.append(np.load(f'/local/home/bdemirel/Projects/HRV_ego/predicted_hrs_v/egoPPG/egoexo4d/{take_name}_hrs.npy'))
                    #
                    # self._hrs.append(np.load(f'/local/home/bjbraun/Projects/egoPPG/predicted_rppgs/egoexo4d/{take_name}_rppgs.npy'))
                    # self._hrvs.append(np.load(f'/local/home/bjbraun/Projects/egoPPG/predicted_hrvs/egoexo4d/{take_name}_hrvs.npy'))
                    # self._rrs.append(np.load(f'/local/home/bjbraun/Projects/egoPPG/predicted_rrs/egoexo4d/{take_name}_rrs.npy'))
                    self._spatial_temporal_idx.append(idx)
                    self._video_meta[clip_idx * self._num_clips + idx] = {}
        assert (
            len(self._path_to_videos) > 0
        ), "Failed to load EgoExo4D split {} from {}".format(
            self._split_idx, path_to_file
        )
        logger.info(
            "Constructing egoexo4d dataloader (size: {}) from {}".format(
                len(self._path_to_videos), path_to_file
            )
        )

    def __getitem__(self, index):
        """
        Given the video index, return the list of frames, label, and video
        index if the video can be fetched and decoded successfully, otherwise
        repeatly find a random video that can be decoded as a replacement.
        Args:
            index (int): the video index provided by the pytorch sampler.
        Returns:
            frames (tensor): the frames of sampled from the video. The dimension
                is `channel` x `num frames` x `height` x `width`.
            label (int): the label of the current video.
            index (int): if the video provided by pytorch sampler can be
                decoded, then return the index of the video. If not, return the
                index of the video replacement that can be decoded.
        """
        short_cycle_idx = None
        # When short cycle is used, input index is a tupple.
        if isinstance(index, tuple):
            index, short_cycle_idx = index

        if self.mode in ["train", "val"]:
            # -1 indicates random sampling.
            temporal_sample_index = -1
            spatial_sample_index = -1
            min_scale = self.cfg.DATA.TRAIN_JITTER_SCALES[0]
            max_scale = self.cfg.DATA.TRAIN_JITTER_SCALES[1]
            crop_size = self.cfg.DATA.TRAIN_CROP_SIZE
            if short_cycle_idx in [0, 1]:
                crop_size = int(
                    round(
                        self.cfg.MULTIGRID.SHORT_CYCLE_FACTORS[short_cycle_idx]
                        * self.cfg.MULTIGRID.DEFAULT_S
                    )
                )
            if self.cfg.MULTIGRID.DEFAULT_S > 0:
                # Decreasing the scale is equivalent to using a larger "span"
                # in a sampling grid.
                min_scale = int(
                    round(
                        float(min_scale)
                        * crop_size
                        / self.cfg.MULTIGRID.DEFAULT_S
                    )
                )
        elif self.mode in ["test"]:
            temporal_sample_index = (
                self._spatial_temporal_idx[index]
                // self.cfg.TEST.NUM_SPATIAL_CROPS
            )
            # spatial_sample_index is in [0, 1, 2]. Corresponding to left,
            # center, or right if width is larger than height, and top, middle,
            # or bottom if height is larger than width.
            spatial_sample_index = (
                (
                    self._spatial_temporal_idx[index]
                    % self.cfg.TEST.NUM_SPATIAL_CROPS
                )
                if self.cfg.TEST.NUM_SPATIAL_CROPS > 1
                else 1
            )
            min_scale, max_scale, crop_size = (
                [self.cfg.DATA.TEST_CROP_SIZE] * 3
                if self.cfg.TEST.NUM_SPATIAL_CROPS > 1
                else [self.cfg.DATA.TRAIN_JITTER_SCALES[0]] * 2
                + [self.cfg.DATA.TEST_CROP_SIZE]
            )
            # The testing is deterministic and no jitter should be performed.
            # min_scale, max_scale, and crop_size are expect to be the same.
            assert len({min_scale, max_scale}) == 1
        else:
            raise NotImplementedError(
                "Does not support {} mode".format(self.mode)
            )
        sampling_rate = utils.get_random_sampling_rate(
            self.cfg.MULTIGRID.LONG_CYCLE_SAMPLING_RATE,
            self.cfg.DATA.SAMPLING_RATE,
        )
        # Try to decode and sample a clip from a video. If the video can not be
        # decoded, repeatly find a random video replacement that can be decoded.
        for i_try in range(self._num_retries):
            video_container = None
            try:
                video_container = container.get_video_container(
                    self._path_to_videos[index],
                    self.cfg.DATA_LOADER.ENABLE_MULTI_THREAD_DECODE,
                    self.cfg.DATA.DECODING_BACKEND,
                )
            except Exception as e:
                logger.info(
                    "Failed to load video from {} with error {}".format(
                        self._path_to_videos[index], e
                    )
                )
            # Select a random video if the current video was not able to access.
            if video_container is None:
                logger.warning(
                    "Failed to meta load video idx {} from {}; trial {}".format(
                        index, self._path_to_videos[index], i_try
                    )
                )
                if self.mode not in ["test"] and i_try > self._num_retries // 2:
                    # let's try another one
                    index = random.randint(0, len(self._path_to_videos) - 1)
                continue

            # Decode video. Meta info is used to perform selective decoding.
            frames, start_idx_vid, end_idx_vid = decoder.decode(
                video_container,
                sampling_rate,
                self.cfg.DATA.NUM_FRAMES,
                temporal_sample_index,
                self.cfg.TEST.NUM_ENSEMBLE_VIEWS,
                video_meta=self._video_meta[index],
                target_fps=self.cfg.DATA.TARGET_FPS,
                backend=self.cfg.DATA.DECODING_BACKEND,
                max_spatial_scale=min_scale,
            )

            # hrs_out = torch.Tensor(self._hrs[index][int(start_idx_vid):int(end_idx_vid)])
            # hrs_out = torch.Tensor(self._hrs[index][int(start_idx_vid):int(start_idx_vid) + 256])
            # if int(end_idx_vid) > self._hrs[index].shape[0]:
            #     hrs_out = self._hrs[index][-256:]
            # else:
                # hrs_out = torch.Tensor(self._hrs[index][int(start_idx_vid):int(start_idx_vid) + 256])
            #     hrs_out = self._hrs[index][int(start_idx_vid):int(end_idx_vid)]

            # if hrs_out.shape[0] != 256:
            #     hrs_out = resample_signal(hrs_out, 256, 'cubic')

            if not self.cfg.DATA.USE_BP:
                # Get HRVs
                hrvs_out = self._hrvs[index]
                hr_v = hrvs_out[0::2]
                hr_log = hrvs_out[1::2]

                hr_v = torch.Tensor(hr_v)
                hr_log = torch.Tensor(hr_log)
                #
                # hrvs_out = hr_v
                # hrvs_out = torch.cat([hr_v, hr_log], dim=0)

                # Get HRs
                hrs_out = self._hrs[index]
                hrs_out = [np.nanmean(hrs_out), np.nanstd(hrs_out), np.nanmin(hrs_out), np.nanmax(hrs_out), np.nanmean(np.diff(hrs_out))]
                hrs_out = torch.Tensor(hrs_out)

            """if self._hrs[index].shape[0] < 256 or hrs_out.shape[0] != 256:
                print(index)
                print(start_idx_vid)
                print(end_idx_vid)
                print(self._path_to_videos[index])
                print(self._hrs[index].shape)
                print(hrs_out.shape)
                print(hrs_out)"""
            # hrs_out = torch.mean(hrs_out)

            """hrs_temp = self._hrs[index][:int(end_idx_vid)]
            indexes = np.unique(hrs_temp, return_index=True)[1]
            hrs_out = torch.Tensor([hrs_temp[index] for index in sorted(indexes)])
            if hrs_out.shape[0] > 2:
                hrs_out = torch.Tensor(hrs_out[-3:])
            elif hrs_out.shape[0] == 2:
                hrs_out = torch.Tensor([hrs_out[0], hrs_out[0], hrs_out[1]])
            elif hrs_out.shape[0] == 1:
                hrs_out = torch.Tensor([hrs_out[0], hrs_out[0], hrs_out[0]])
            else:
                raise ValueError('No HRs found!')"""
            # hrs_out = decoder.temporal_sampling(hrs_out, 0, int(end_idx_vid) - int(start_idx_vid),
            #                                     self.cfg.DATA.NUM_FRAMES)

            # If decoding failed (wrong format, video is too short, and etc),
            # select another video.
            if frames is None:
                logger.warning(
                    "Failed to decode video idx {} from {}; trial {}".format(
                        index, self._path_to_videos[index], i_try
                    )
                )
                if self.mode not in ["test"] and i_try > self._num_retries // 2:
                    # let's try another one
                    index = random.randint(0, len(self._path_to_videos) - 1)
                continue


            label = self._labels[index]

            # Perform color normalization.
            frames = utils.tensor_normalize(
                frames, self.cfg.DATA.MEAN, self.cfg.DATA.STD
            )

            # T H W C -> C T H W.
            frames = frames.permute(3, 0, 1, 2)
            # Perform data augmentation.
            frames = utils.spatial_sampling(
                frames,
                spatial_idx=spatial_sample_index,
                min_scale=min_scale,
                max_scale=max_scale,
                crop_size=crop_size,
                random_horizontal_flip=self.cfg.DATA.RANDOM_FLIP,
                inverse_uniform_sampling=self.cfg.DATA.INV_UNIFORM_SAMPLE,
            )

            if not self.cfg.MODEL.ARCH in ['vit']:
                frames = utils.pack_pathway_output(self.cfg, frames)
            else:
                # Perform temporal sampling from the fast pathway.
                frames = torch.index_select(
                     frames,
                     1,
                     torch.linspace(
                         0, frames.shape[1] - 1, self.cfg.DATA.NUM_FRAMES

                     ).long(),
                )

            # return [frames, hrs_out], label, index, {} # hr
            # import pdb; pdb.set_trace()
            if self.cfg.DATA.USE_BP:
                if getattr(self.cfg.DATA, "USE_BP_HRV", False):
                    hrv = self._hrvs[index]
                    return [frames, torch.from_numpy(self._bps[index].copy()),
                            torch.from_numpy(hrv[0::2].copy()), torch.from_numpy(hrv[1::2].copy())], label, index, {}
                return [frames, torch.from_numpy(self._bps[index].copy())], label, index, {}
            return [frames, hr_v, hr_log], label, index, {} # hrv
        else:
            raise RuntimeError(
                "Failed to fetch video after {} retries.".format(
                    self._num_retries
                )
            )

    def __len__(self):
        """
        Returns:
            (int): the number of videos in the dataset.
        """
        return len(self._path_to_videos)
