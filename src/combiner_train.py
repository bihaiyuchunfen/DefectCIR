import json
import os
import multiprocessing
import random
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from statistics import mean, harmonic_mean, geometric_mean
from typing import List
import clip
import numpy as np
import pandas as pd
import torch
from torch import optim, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import (
    DefectCIRDataset,
    base_path,
    get_data_root,
    squarepad_transform,
    targetpad_transform,
)
from combiner import Combiner
from utils import collate_fn, update_train_running_results, set_train_bar_description, save_model, \
    extract_index_features, device
from validate import compute_defect_val_metrics, extract_patch_features_from_clip


def select_reference_features(combiner, reference_pooled, reference_patches, mode):
    """
    Select the reference visual feature used by the Combiner.

    patch_mean/patch_max/patch_text_attention: pass patch tokens to Combiner.
    cls_token: use CLIP encode_image output as the global CLS/pooled representation.
    global_avg_pool: explicitly average spatial patch tokens before the Combiner.
    """
    if mode in ("patch_mean", "patch_max", "patch_text_attention"):
        if reference_patches is None:
            raise ValueError(f"{mode} requires spatial patch features")
        # Register the projector before the optimizer's parameter-group check.
        if reference_patches.size(-1) != combiner.image_projection_layer.in_features:
            combiner._ensure_patch_projector(reference_patches.size(-1))
        return reference_patches

    if mode == "cls_token":
        return reference_pooled

    if mode == "global_avg_pool":
        if reference_patches is None:
            return reference_pooled
        if reference_patches.size(-1) != combiner.image_projection_layer.in_features:
            combiner._ensure_patch_projector(reference_patches.size(-1))
            reference_patches = combiner.patch_projector(reference_patches)
        return reference_patches.mean(dim=1)

    raise ValueError(
        "reference_feature_mode should be patch_mean, patch_max, "
        "patch_text_attention, cls_token, or global_avg_pool"
    )

def combiner_training_defect(projection_dim: int, hidden_dim: int, num_epochs: int, clip_model_name: str,
                           combiner_lr: float, batch_size: int, clip_bs: int, validation_frequency: int, transform: str,
                           save_training: bool, save_best: bool, deterministic: bool = False,
                           num_workers: int = 8, **kwargs):
    """
    Train the Combiner on DefectCIR dataset keeping frozen the CLIP model
    :param projection_dim: Combiner projection dimension
    :param hidden_dim: Combiner hidden dimension
    :param num_epochs: number of epochs
    :param clip_model_name: CLIP model you want to use: "RN50", "RN101", "RN50x4"...
    :param combiner_lr: Combiner learning rate
    :param batch_size: batch size of the Combiner training
    :param clip_bs: batch size of the CLIP feature extraction
    :param validation_frequency: validation frequency expressed in epoch
    :param transform: preprocess transform you want to use. Should be in ['clip', 'squarepad', 'targetpad']. When
                targetpad is also required to provide `target_ratio` kwarg.
    :param save_training: when True save the weights of the Combiner network
    :param save_best: when True save only the weights of the best Combiner wrt three different averages of the metrics
    :param kwargs: if you use the `targetpad` transform you should prove `target_ratio` as kwarg. If you want to load a
                fine-tuned version of clip you should provide `clip_model_path` as kwarg.
    """

    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)

    seed = kwargs.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    training_start = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    mode_name = kwargs.get('reference_feature_mode', 'patch_mean')
    output_root = Path(kwargs.get('output_dir') or base_path / 'models')
    training_path = output_root / f"combiner_trained_on_defect_{clip_model_name}_{mode_name}_{training_start}"
    training_path.mkdir(exist_ok=False, parents=True)

    run_config = {
        **kwargs,
        'projection_dim': projection_dim,
        'hidden_dim': hidden_dim,
        'num_epochs': num_epochs,
        'clip_model_name': clip_model_name,
        'combiner_lr': combiner_lr,
        'batch_size': batch_size,
        'clip_bs': clip_bs,
        'validation_frequency': validation_frequency,
        'transform': transform,
        'save_training': save_training,
        'save_best': save_best,
        'deterministic': deterministic,
        'num_workers': num_workers,
        'seed': seed,
        'reference_feature_mode': mode_name,
        'defectcir_data_root': str(get_data_root()),
    }
    with (training_path / 'training_hyperparameters.json').open('w', encoding='utf-8') as file:
        json.dump(run_config, file, sort_keys=True, indent=4)

    clip_model, clip_preprocess = clip.load(clip_model_name, device=device, jit=False)

    clip_model.eval()
    input_dim = clip_model.visual.input_resolution
    feature_dim = clip_model.visual.output_dim

    if transform == "clip":
        preprocess = clip_preprocess
        print('CLIP default preprocess pipeline is used')
    elif transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        target_ratio = kwargs['target_ratio']
        preprocess = targetpad_transform(target_ratio, input_dim)
        print(f'Target pad with {target_ratio} preprocess pipeline is used')
    else:
        raise ValueError("Preprocess transform should be in ['clip', 'squarepad', 'targetpad']")

    if kwargs.get("clip_model_path"):
        print('Trying to load the fine-tuned CLIP model')
        clip_model_path = kwargs["clip_model_path"]
        state_dict = torch.load(clip_model_path, map_location=device)
        clip_model.load_state_dict(state_dict["CLIP"])
        print('CLIP model loaded successfully')

    clip_model = clip_model.float()
    reference_feature_mode = kwargs.get("reference_feature_mode", "patch_mean")
    if reference_feature_mode not in ["patch_mean", "patch_max", "patch_text_attention",
                                      "cls_token", "global_avg_pool"]:
        raise ValueError(
            "Unknown reference_feature_mode"
        )
    print(f"Reference feature mode: {reference_feature_mode}")

    # Define the validation datasets and extract the validation index features
    relative_val_dataset = DefectCIRDataset('val', 'relative', preprocess)
    classic_val_dataset = DefectCIRDataset('val', 'classic', preprocess) # image_name, image, contain ref and tgt
    val_index_features, val_index_names = extract_index_features(classic_val_dataset, clip_model, num_workers=num_workers)

    # Define the combiner and the train dataset
    pooling = {"patch_max": "max", "patch_text_attention": "text_attention"}.get(
        reference_feature_mode, "mean")
    combiner = Combiner(feature_dim, projection_dim, hidden_dim, patch_pooling=pooling)
    combiner = combiner.to(device, non_blocking=True)
    # Optionally load a pre-trained Combiner to warm-start training
    if kwargs.get('combiner_path'):
        combiner_path = kwargs['combiner_path']
        print('Trying to load pre-trained Combiner weights from', combiner_path)
        combiner_state = torch.load(combiner_path, map_location=device)

        if 'Combiner' in combiner_state:
            state = combiner_state['Combiner']
        else:
            state = combiner_state

        if 'patch_projector.weight' in state:
            in_dim  = state['patch_projector.weight'].shape[1]
            out_dim = state['patch_projector.weight'].shape[0]
            combiner.patch_projector = torch.nn.Linear(in_dim, out_dim).to(device)
            combiner._patch_in_dim = in_dim
            print(f'[Combiner] pre-initialized patch_projector {in_dim}->{out_dim}')

        combiner.load_state_dict(state)
        print('Combiner loaded successfully')
    relative_train_dataset = DefectCIRDataset('train', 'relative', preprocess)
    if batch_size > len(relative_train_dataset):
        raise ValueError(f'Batch size {batch_size} exceeds the {len(relative_train_dataset)} training pairs')
    relative_train_loader = DataLoader(dataset=relative_train_dataset, batch_size=batch_size, num_workers=num_workers,
                                       pin_memory=True, collate_fn=collate_fn, drop_last=True,
                                       shuffle=True, generator=torch.Generator().manual_seed(seed))

    combiner_parameters = [
        param for name, param in combiner.named_parameters()
        if not name.startswith('patch_projector.')
    ]
    optimizer = optim.Adam(combiner_parameters, lr=combiner_lr)

    crossentropy_criterion = nn.CrossEntropyLoss()
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # When save_best == True initialize the best results to zero
    if save_best:
        best_harmonic = 0
        best_geometric = 0
        best_arithmetic = 0

    training_log_frame = pd.DataFrame()
    validation_log_frame = pd.DataFrame()

    # Start with the training loop
    print('Training loop started')
    for epoch in range(num_epochs):
        if torch.cuda.is_available():
            clip.model.convert_weights(clip_model)
        if True:
            train_running_results = {'images_in_epoch': 0, 'accumulated_train_loss': 0}
            combiner.train()
            train_bar = tqdm(relative_train_loader, ncols=150)
            for idx, batch in enumerate(train_bar):
                reference_images, target_images, captions = batch
                images_in_batch = reference_images.size(0)
                step = len(train_bar) * epoch + idx

                optimizer.zero_grad()

                reference_images = reference_images.to(device, non_blocking=True)
                target_images = target_images.to(device, non_blocking=True)
                text_inputs = clip.tokenize(captions, truncate=True).to(device, non_blocking=True)

                with torch.no_grad():
                    reference_pooled_list = []
                    reference_patch_list = []
                    for mini_batch in torch.split(reference_images, clip_bs):
                        pooled, patches, ph, pw = extract_patch_features_from_clip(clip_model, mini_batch, feature_dim)
                        reference_pooled_list.append(pooled)
                        reference_patch_list.append(patches)
                    reference_pooled = torch.vstack(reference_pooled_list)
                    if any(p is None for p in reference_patch_list):
                        print(f"reference_patch_list is None!")
                        reference_patches = None
                    else:
                        reference_patches = torch.cat(reference_patch_list, dim=0)

                    target_pooled_list = []
                    target_patch_list = []
                    for mini_batch in torch.split(target_images, clip_bs):
                        pooled_t, patches_t, ph_t, pw_t = extract_patch_features_from_clip(clip_model, mini_batch, feature_dim)
                        target_pooled_list.append(pooled_t)
                        target_patch_list.append(patches_t)
                    target_features = torch.vstack(target_pooled_list)
                    if any(p is None for p in target_patch_list):
                        print(f"target_patch_list is None!")
                        target_patches = None
                    else:
                        target_patches = torch.cat(target_patch_list, dim=0)

                    text_inputs_list = torch.split(text_inputs, clip_bs)
                    text_features = torch.vstack(
                        [clip_model.encode_text(mini_batch).float() for mini_batch in text_inputs_list])

                if idx == 0 and epoch == 0:
                    print(f"\n[DEBUG] reference_patches={None if reference_patches is None else reference_patches.shape},",
                          f"reference_pooled={reference_pooled.shape},",
                          f"text_features={text_features.shape}, target_features={target_features.shape}")

                with torch.amp.autocast('cuda', enabled=use_amp):
                    reference_features = select_reference_features(
                        combiner,
                        reference_pooled.to(device, non_blocking=True),
                        None if reference_patches is None else reference_patches.to(device, non_blocking=True),
                        reference_feature_mode,
                    )
                    if combiner.patch_projector is not None and not getattr(combiner, '_patch_proj_registered', False):
                        optimizer.add_param_group({'params': combiner.patch_projector.parameters(), 'lr': 2e-4})
                        combiner._patch_proj_registered = True

                    logits = combiner(reference_features, text_features, target_features)

                    ground_truth = torch.arange(images_in_batch, dtype=torch.long, device=device)
                    ce_loss = crossentropy_criterion(logits, ground_truth)

                if not torch.isfinite(ce_loss):
                    print(f"Non-finite loss at epoch {epoch} step {step}: ce={ce_loss.item()}")
                    raise RuntimeError("Non-finite loss encountered")

                scaler.scale(ce_loss).backward()
                try:
                    scaler.unscale_(optimizer)
                except Exception:
                    pass
                torch.nn.utils.clip_grad_norm_(combiner.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                update_train_running_results(train_running_results, ce_loss.detach(), images_in_batch)
                set_train_bar_description(train_bar, epoch, num_epochs, train_running_results)

            train_epoch_loss = float(
                train_running_results['accumulated_train_loss'] / train_running_results['images_in_epoch'])
            training_log_frame = pd.concat(
                [training_log_frame,
                 pd.DataFrame(data={'epoch': epoch, 'train_epoch_loss': train_epoch_loss,
                                    'train_epoch_ce_loss': train_epoch_loss}, index=[0])])
            training_log_frame.to_csv(str(training_path / 'train_metrics.csv'), index=False)

        if epoch % validation_frequency == 0:
            clip_model = clip_model.float()
            if True:
                combiner.eval()

                # Compute and log validation metrics
                results = compute_defect_val_metrics(relative_val_dataset, clip_model, val_index_features,
                                                   val_index_names, combiner.combine_features, clip_bs=clip_bs,
                                                   reference_feature_mode=reference_feature_mode,
                                                   combiner=combiner, num_workers=num_workers)
                recall_at1, recall_at5, recall_at10, recall_at50 = results

                results_dict = {
                    'recall_at1': recall_at1,
                    'recall_at5': recall_at5,
                    'recall_at10': recall_at10,
                    'recall_at50': recall_at50,
                    'arithmetic_mean': mean(results),
                    'harmonic_mean': harmonic_mean(results),
                    'geometric_mean': geometric_mean(results)
                }

                print(json.dumps(results_dict, indent=4))

                log_dict = {'epoch': epoch}
                log_dict.update(results_dict)
                validation_log_frame = pd.concat([validation_log_frame, pd.DataFrame(data=log_dict, index=[0])])
                validation_log_frame.to_csv(str(training_path / 'validation_metrics.csv'), index=False)

                if save_training:
                    if save_best and results_dict['arithmetic_mean'] > best_arithmetic:
                        best_arithmetic = results_dict['arithmetic_mean']
                        save_model('combiner_arithmetic', epoch, combiner, training_path)
                    if save_best and results_dict['harmonic_mean'] > best_harmonic:
                        best_harmonic = results_dict['harmonic_mean']
                        save_model('combiner_harmonic', epoch, combiner, training_path)
                    if save_best and results_dict['geometric_mean'] > best_geometric:
                        best_geometric = results_dict['geometric_mean']
                        save_model('combiner_geometric', epoch, combiner, training_path)
                    if not save_best:
                        save_model(f'combiner_{epoch}', epoch, combiner, training_path)

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--dataset", default='DefectCIR', type=str,help="should be 'DefectCIR'")
    parser.add_argument("--projection-dim", default=640 * 4, type=int, help='Combiner projection dim')
    parser.add_argument("--hidden-dim", default=640 * 8, type=int, help="Combiner hidden dim")
    parser.add_argument("--num-epochs", default=300, type=int, help="number training epochs")
    parser.add_argument("--clip-model-name", default="RN50x4", type=str, help="CLIP model to use, e.g 'RN50', 'RN50x4'")
    parser.add_argument("--clip-model-path", type=str, help="Path to the fine-tuned CLIP model")
    parser.add_argument("--combiner-path", type=str, help="Path to a pre-trained Combiner checkpoint to warm-start")
    parser.add_argument("--combiner-lr", default=2e-5, type=float, help="Combiner learning rate")
    parser.add_argument("--batch-size", default=1024, type=int, help="Batch size of the Combiner training")
    parser.add_argument("--clip-bs", default=32, type=int, help="Batch size during CLIP feature extraction")
    parser.add_argument("--seed", default=42, type=int, help="Training and data shuffle seed")
    parser.add_argument("--deterministic", action='store_true',
                        help="Require deterministic PyTorch operations")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers, use 0 for in-process loading")
    parser.add_argument("--validation-frequency", default=3, type=int, help="Validation frequency expressed in epochs")
    parser.add_argument("--target-ratio", default=1.25, type=float, help="TargetPad target ratio")
    parser.add_argument("--transform", default="targetpad", type=str,
                        help="Preprocess pipeline, should be in ['clip', 'squarepad', 'targetpad'] ")
    parser.add_argument("--reference-feature-mode", default="patch_mean", type=str,
                        choices=["patch_mean", "patch_max", "patch_text_attention",
                                 "cls_token", "global_avg_pool"],
                        help="Ablation mode for reference visual features")
    parser.add_argument("--save-training", dest="save_training", action='store_true',
                        help="Whether save the training model")
    parser.add_argument("--save-best", dest="save_best", action='store_true',
                        help="Save only the best model during training")
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Parent directory for timestamped checkpoints (default: DefectCIR/models)')
    args = parser.parse_args()

    if args.dataset.lower() not in ['defectcir']:
        raise ValueError("Dataset should be 'DefectCIR'")

    training_hyper_params = {
        "projection_dim": args.projection_dim,
        "hidden_dim": args.hidden_dim,
        "num_epochs": args.num_epochs,
        "clip_model_name": args.clip_model_name,
        "clip_model_path": args.clip_model_path,
        "combiner_path": args.combiner_path,
        "combiner_lr": args.combiner_lr,
        "batch_size": args.batch_size,
        "clip_bs": args.clip_bs,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "num_workers": args.num_workers,
        "validation_frequency": args.validation_frequency,
        "transform": args.transform,
        "target_ratio": args.target_ratio,
        "save_training": args.save_training,
        "save_best": args.save_best,
        "reference_feature_mode": args.reference_feature_mode,
        "output_dir": args.output_dir,
    }

    print("Comet logging DISABLED (comet-related code removed)")

    if args.dataset.lower() == 'defectcir':
        combiner_training_defect(**training_hyper_params)
