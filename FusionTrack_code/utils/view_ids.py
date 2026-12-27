"""Opt-in research switch. Camera rows follow UAV_V's training dataset order."""
from pathlib import Path

import torch


def _enabled(config):
    enabled = config.get("FORWARD_VIEW_IDS", False)
    if type(enabled) is not bool:
        raise TypeError("FORWARD_VIEW_IDS must be bool")
    return enabled


def _rows(config, backbone):
    if config.get("DATASET") != "UAV_V":
        raise ValueError("no verified camera mapping outside UAV_V")
    if not config.get("USE_VIEW_EMBEDDING", True) or backbone.view_embedding is None:
        raise ValueError("candidate requires a view embedding table")
    count = backbone.view_embedding.view_embedding.num_embeddings
    if config.get("VIEW_POINT") != count:
        raise ValueError("training VIEW_POINT must match table rows")
    return {f"c00{i+1}": i for i in range(count)}


def train_view_ids(config, backbone, frame, batch, camera, frame_idx):
    if not _enabled(config):
        return None
    rows = _rows(config, backbone)
    if camera not in rows:
        raise ValueError(f"unknown training camera {camera}")
    imgs, infos = batch["imgs"], batch.get("infos")
    if infos is None or len(imgs) != len(infos) or len(imgs) != frame.tensors.shape[0]:
        raise ValueError("expected one info sequence per image sample")
    ids = []
    for b, images in enumerate(imgs):
        if not 0 <= frame_idx < len(images) or len(infos[b]) != len(images):
            raise ValueError(f"missing or misaligned frame {frame_idx} for sample {b}")
        info = infos[b][frame_idx]
        if info.get("view_name") != camera:
            raise ValueError(f"expected view_name {camera} for sample {b}")
        row = info.get("view_id")
        if type(row) is not int or row != rows[camera]:
            raise ValueError(f"expected view_id {rows[camera]} for {camera}, sample {b}")
        ids.append(row)
    return torch.tensor(ids, dtype=torch.long, device=frame.tensors.device)


def submit_view_ids(config, training, backbone, frame, camera, paths):
    enabled = _enabled(config)
    if enabled != _enabled(training):
        raise ValueError("FORWARD_VIEW_IDS conflict between training and submission")
    if not enabled:
        return None
    rows = _rows(training, backbone)
    if config.get("DATASET") != "UAV_V" or camera is None:
        raise ValueError("candidate requires verified UAV_V camera metadata")
    if camera not in rows or rows[camera] >= config["VIEW_POINT"]:
        raise ValueError(f"camera {camera} outside training or submission mapping")
    if not isinstance(paths, (tuple, list)) or len(paths) != frame.tensors.shape[0]:
        raise ValueError("expected one image path per sample")
    ids = []
    for path in paths:
        if Path(path).parent.name != camera:
            raise ValueError(f"image path does not match camera {camera}")
        ids.append(rows[camera])
    return torch.tensor(ids, dtype=torch.long, device=frame.tensors.device)
