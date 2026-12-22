# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Data loader."""

import itertools
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import RandomSampler

from timesformer.datasets.multigrid_helper import ShortCycleBatchSampler
from functools import partial

from . import utils as utils
from .build import build_dataset


def detection_collate(batch):
    """
    Collate function for detection task. Concatanate bboxes, labels and
    metadata from different samples in the first dimension instead of
    stacking them to have a batch-size dimension.
    Args:
        batch (tuple or list): data batch to collate.
    Returns:
        (tuple): collated detection data batch.
    """
    inputs, labels, video_idx, extra_data = zip(*batch)
    inputs, video_idx = default_collate(inputs), default_collate(video_idx)
    labels = torch.tensor(np.concatenate(labels, axis=0)).float()

    collated_extra_data = {}
    for key in extra_data[0].keys():
        data = [d[key] for d in extra_data]
        if key == "boxes" or key == "ori_boxes":
            # Append idx info to the bboxes before concatenating them.
            bboxes = [
                np.concatenate(
                    [np.full((data[i].shape[0], 1), float(i)), data[i]], axis=1
                )
                for i in range(len(data))
            ]
            bboxes = np.concatenate(bboxes, axis=0)
            collated_extra_data[key] = torch.tensor(bboxes).float()
        elif key == "metadata":
            collated_extra_data[key] = torch.tensor(
                list(itertools.chain(*data))
            ).view(-1, 2)
        else:
            collated_extra_data[key] = default_collate(data)

    return inputs, labels, video_idx, collated_extra_data


def phys_collate(batch, pad_value=float('nan')):
    inputs, labels, video_idx, extra = zip(*batch)
    frames_list, hr_v_list, hr_log_list = zip(*inputs)
    frames = torch.stack(frames_list, 0)

    trimmed_v, trimmed_l, lengths = [], [], []
    for v, l in zip(hr_v_list, hr_log_list):
        L = min(v.numel(), l.numel())
        trimmed_v.append(v[:L]); trimmed_l.append(l[:L]); lengths.append(L)
    lengths = torch.tensor(lengths, dtype=torch.long)
    max_len = int(lengths.max().item())
    pad1d = lambda x: torch.nn.functional.pad(x, (0, max_len - x.numel()), value=pad_value)

    hr_v  = torch.stack([pad1d(x) for x in trimmed_v], 0)      # [B, T]
    hr_log = torch.stack([pad1d(x) for x in trimmed_l], 0)     # [B, T]

    labels = torch.as_tensor(labels)
    video_idx = torch.as_tensor(video_idx)
    return [frames, hr_v, hr_log, lengths], labels, video_idx, {}


def bp_hrv_collate(batch, pad_value=float('nan')):
    inputs, labels, video_idx, extra = zip(*batch)
    frames, bp, hr, logv = zip(*inputs)
    lengths = torch.tensor([v.numel() for v in hr], dtype=torch.long)
    if any(v.ndim != 1 or l.shape != v.shape or not v.numel() or
           not torch.isfinite(v).all() or not torch.isfinite(l).all() for v, l in zip(hr, logv)):
        raise ValueError("Joint HRV inputs must be nonempty finite paired sequences")
    padded_hr = torch.nn.utils.rnn.pad_sequence(hr, batch_first=True, padding_value=pad_value)
    padded_logv = torch.nn.utils.rnn.pad_sequence(logv, batch_first=True, padding_value=pad_value)
    return [torch.stack(frames), torch.stack(bp), padded_hr, padded_logv, lengths], \
        torch.as_tensor(labels), torch.as_tensor(video_idx), {}


def construct_loader(cfg, split, is_precise_bn=False):
    """
    Constructs the data loader for the given dataset.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        split (str): the split of the data loader. Options include `train`,
            `val`, and `test`.
    """
    assert split in ["train", "val", "test"]
    if split in ["train"]:
        dataset_name = cfg.TRAIN.DATASET
        batch_size = int(cfg.TRAIN.BATCH_SIZE / max(1, cfg.NUM_GPUS))
        shuffle = True
        drop_last = True
    elif split in ["val"]:
        dataset_name = cfg.TRAIN.DATASET
        batch_size = int(cfg.TRAIN.BATCH_SIZE / max(1, cfg.NUM_GPUS))
        shuffle = False
        drop_last = False
    elif split in ["test"]:
        dataset_name = cfg.TEST.DATASET
        batch_size = int(cfg.TEST.BATCH_SIZE / max(1, cfg.NUM_GPUS))
        shuffle = False
        drop_last = False

    # Construct the dataset
    dataset = build_dataset(dataset_name, cfg, split)

    if cfg.MULTIGRID.SHORT_CYCLE and split in ["train"] and not is_precise_bn:
        # Create a sampler for multi-process training
        sampler = utils.create_sampler(dataset, shuffle, cfg)
        batch_sampler = ShortCycleBatchSampler(
            sampler, batch_size=batch_size, drop_last=drop_last, cfg=cfg
        )
        # Create a loader
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
            worker_init_fn=utils.loader_worker_init_fn(dataset),
        )
    else:
        collate = _select_collate_fn(cfg)
        # Create a sampler for multi-process training
        sampler = utils.create_sampler(dataset, shuffle, cfg)
        # Create a loader
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(False if sampler else shuffle),
            sampler=sampler,
            num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
            drop_last=drop_last,
            # collate_fn=detection_collate if cfg.DETECTION.ENABLE else None,
            collate_fn=collate,
            worker_init_fn=utils.loader_worker_init_fn(dataset),
        )
    return loader


def shuffle_dataset(loader, cur_epoch):
    """ "
    Shuffles the data.
    Args:
        loader (loader): data loader to perform shuffle.
        cur_epoch (int): number of the current epoch.
    """
    sampler = (
        loader.batch_sampler.sampler
        if isinstance(loader.batch_sampler, ShortCycleBatchSampler)
        else loader.sampler
    )
    assert isinstance(
        sampler, (RandomSampler, DistributedSampler)
    ), "Sampler type '{}' not supported".format(type(sampler))
    # RandomSampler handles shuffling automatically
    if isinstance(sampler, DistributedSampler):
        # DistributedSampler shuffles data based on epoch
        sampler.set_epoch(cur_epoch)

def _select_collate_fn(cfg):
    if cfg.DETECTION.ENABLE:
        return detection_collate
    if getattr(cfg.DATA, "USE_BP_HRV", False):
        return partial(bp_hrv_collate, pad_value=cfg.DATA.HRV_PAD_VALUE)
    if getattr(cfg.DATA, "USE_HRV", False):
        return partial(phys_collate, pad_value=cfg.DATA.HRV_PAD_VALUE)
    return None
