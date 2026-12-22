import multiprocessing
from argparse import ArgumentParser
from operator import itemgetter
from pathlib import Path
from statistics import mean
from typing import List, Tuple

import clip
import numpy as np
import torch
import torch.nn.functional as F
from clip.model import CLIP
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import squarepad_transform, targetpad_transform, DefectCIRDataset
from combiner import Combiner
from utils import extract_index_features, collate_fn, element_wise_sum, device

def extract_patch_features_from_clip(clip_model, images: torch.Tensor, target_dim: int):
    """
    Try to extract spatial/patch-level features from CLIP visual backbone.
    Returns: pooled_feats (B, D), patch_feats (B, k_len, C), (patch_h, patch_w)

    The function hooks a candidate submodule of clip_model.visual and captures its
    output tensor. If that tensor is 4D (B,C,H,W) we flatten to (B, H*W, C). If the
    tensor is 3D (B,N,D) with N>1 we use it directly. No projection is performed here;
    any necessary mapping to the CLIP feature dimension is handled by the Combiner.
    The pooled features are always produced via `clip_model.encode_image`.
    """
    device = images.device

    # helper to find candidate module
    named = list(clip_model.visual.named_modules())
    patterns = ['layer4', 'layer3', 'transformer', 'resblocks', 'stem', 'conv', 'attnpool']

    candidate = None
    for pat in patterns:
        matches = [m for n, m in named if pat in n]
        if matches:
            candidate = matches[-1]
            break

    captured = {}
    hooks = []
    if candidate is not None:
        def _hook(mod, inp, out):
            captured['out'] = out.detach()

        hooks.append(candidate.register_forward_hook(_hook))

    with torch.no_grad():
        pooled = clip_model.encode_image(images)

    # remove hooks
    for h in hooks:
        h.remove()

    patch_feats = None
    patch_h = patch_w = None
    if 'out' in captured:
        t = captured['out']
        if t.dim() == 4:
            B, C, H, W = t.shape
            patch_h, patch_w = H, W
            patch_feats = t.view(B, C, H * W).permute(0, 2, 1).contiguous()
        elif t.dim() == 3:
            if t.shape[0] > t.shape[1]:
                t = t.permute(1, 0, 2).contiguous()
            B, N, D = t.shape
            if N > 1:
                patch_feats = t[:, 1:, :]
                n_patches = patch_feats.shape[1]
                patch_h = patch_w = int(n_patches ** 0.5) if int(n_patches ** 0.5) ** 2 == n_patches else None

    return pooled.float(), patch_feats.float() if patch_feats is not None else None, patch_h, patch_w


def select_reference_features_for_val(combiner, reference_pooled, reference_patches, mode):
    if mode in ("patch_mean", "patch_max", "patch_text_attention"):
        if reference_patches is None:
            raise ValueError(f"{mode} requires spatial patch features")
        if (combiner is not None and
                reference_patches.size(-1) != combiner.image_projection_layer.in_features and
                combiner.patch_projector is None):
            raise ValueError(f"{mode} requires a trained patch projector")
        return reference_patches

    if mode == "cls_token":
        return reference_pooled

    if mode == "global_avg_pool":
        if reference_patches is None:
            return reference_pooled
        if combiner is not None and reference_patches.size(-1) != combiner.image_projection_layer.in_features:
            combiner._ensure_patch_projector(reference_patches.size(-1))
            reference_patches = combiner.patch_projector(reference_patches)
        return reference_patches.mean(dim=1)

    raise ValueError(
        "reference_feature_mode should be patch_mean, patch_max, "
        "patch_text_attention, cls_token, or global_avg_pool"
    )

def compute_defect_val_metrics(relative_val_dataset: DefectCIRDataset, clip_model: CLIP, index_features: torch.tensor,
                             index_names: List[str], combining_function: callable, clip_bs: int=32,
                             reference_feature_mode: str = "patch_mean",
                             combiner: Combiner = None, num_workers: int = 8) -> Tuple[float, float, float, float]:
    """
    Compute validation metrics on DefectCIR dataset
    :param relative_val_dataset: DefectCIR validation dataset in relative mode
    :param clip_model: CLIP model
    :param index_features: validation index features
    :param index_names: validation index names
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :return: the computed validation metrics
    """
    predicted_features, reference_names, target_names = \
        generate_defect_val_predictions(clip_model, relative_val_dataset, combining_function, index_names,
                                        index_features, clip_bs=clip_bs,
                                        reference_feature_mode=reference_feature_mode,
                                        combiner=combiner, num_workers=num_workers)

    print("Compute DefectCIR validation metrics")

    index_features = F.normalize(index_features, dim=-1).float()

    distances = 1 - predicted_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    reference_mask = torch.tensor(
        sorted_index_names != np.repeat(np.array(reference_names), len(index_names)).reshape(len(target_names), -1))
    sorted_index_names = sorted_index_names[reference_mask].reshape(sorted_index_names.shape[0],
                                                                    sorted_index_names.shape[1] - 1)

    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names) - 1).reshape(len(target_names), -1))

    assert torch.equal(torch.sum(labels, dim=-1).int(), torch.ones(len(target_names)).int())

    recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
    recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

    return recall_at1, recall_at5, recall_at10, recall_at50

def generate_defect_val_predictions(clip_model, relative_val_dataset,
                                     combining_function, index_names, index_features,
                                     clip_bs: int = 32,
                                     reference_feature_mode: str = "patch_mean",
                                     combiner: Combiner = None, num_workers: int = 8):

    print("Compute DefectCIR validation predictions")
    relative_val_loader = DataLoader(dataset=relative_val_dataset, batch_size=clip_bs,
                                     num_workers=num_workers, pin_memory=True, collate_fn=collate_fn)

    feature_dim = clip_model.visual.output_dim
    predicted_features = torch.empty((0, feature_dim)).to(device, non_blocking=True)
    target_names = []
    reference_names = []

    for batch in tqdm(relative_val_loader):
        batch_reference_names, batch_target_names, captions, ref_images = batch[:4]

        text_inputs = clip.tokenize(captions).to(device, non_blocking=True)
        ref_images = ref_images.to(device, non_blocking=True)

        with torch.no_grad():
            text_features = clip_model.encode_text(text_inputs).float()

            ref_pooled_list, ref_patch_list = [], []
            for mini in torch.split(ref_images, clip_bs):
                pooled, patches, _, _ = extract_patch_features_from_clip(
                    clip_model, mini, feature_dim)
                ref_pooled_list.append(pooled)
                ref_patch_list.append(patches)

            reference_pooled = torch.vstack(ref_pooled_list)
            reference_patches = (torch.cat(ref_patch_list, dim=0)
                                 if all(p is not None for p in ref_patch_list)
                                 else None)

            feat_input = select_reference_features_for_val(
                combiner,
                reference_pooled,
                reference_patches,
                reference_feature_mode,
            )
            batch_predicted_features = combining_function(feat_input, text_features)

        predicted_features = torch.vstack(
            (predicted_features, F.normalize(batch_predicted_features, dim=-1)))
        target_names.extend(batch_target_names)
        reference_names.extend(batch_reference_names)

    return predicted_features, reference_names, target_names
