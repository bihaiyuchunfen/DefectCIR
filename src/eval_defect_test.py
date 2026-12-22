import csv
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import List

import clip
import numpy as np
import torch
import torch.nn.functional as F
from clip.model import CLIP
from torch.utils.data import DataLoader
from tqdm import tqdm

from validate import extract_patch_features_from_clip
from data_utils import DefectCIRDataset, targetpad_transform, squarepad_transform
from combiner import Combiner
from utils import extract_index_features, collate_fn, element_wise_sum, device


def eval_defect_test(combining_function, clip_model: CLIP, preprocess: callable, index_features: torch.tensor,
                     index_names: List[str], target_names: List[str], clip_bs: int = 32,
                     predictions_path: Path = None, triplets: list = None, num_workers: int = 4):
    """Compute recalls on DefectCIR test set given ground-truth target list (in dataset order)."""
    # Build relative test dataset to iterate queries (reference images + captions)
    relative_test_dataset = DefectCIRDataset('test', 'relative', preprocess)
    relative_test_loader = DataLoader(dataset=relative_test_dataset, batch_size=32,
                                      num_workers=num_workers, pin_memory=True, collate_fn=collate_fn, shuffle=False)

    predicted_features = torch.empty((0, clip_model.visual.output_dim)).to(device)
    reference_names = []

    for batch in tqdm(relative_test_loader):
        # batch is (reference_names, reference_images, captions)
        batch_reference_names, batch_reference_images, captions = batch

        text_inputs = clip.tokenize(captions).to(device)

        with torch.no_grad():
            text_features = clip_model.encode_text(text_inputs)

            # compute reference image features from provided images
            batch_reference_images = batch_reference_images.to(device)
            reference_images_list = torch.split(batch_reference_images, clip_bs)

            ref_pooled_list, ref_patch_list = [], []
            for mini in reference_images_list:
                pooled, patches, ph, pw = extract_patch_features_from_clip(
                    clip_model, mini, clip_model.visual.output_dim)
                ref_pooled_list.append(pooled)
                ref_patch_list.append(patches)

            reference_pooled = torch.vstack(ref_pooled_list)
            reference_patches = (torch.cat(ref_patch_list, dim=0)
                     if all(p is not None for p in ref_patch_list)
                     else None)

            mode = getattr(combining_function, '_reference_feature_mode', 'patch_mean')
            if mode == 'cls_token' or getattr(combining_function, '_fallback_to_pooled', False):
                feat_input = reference_pooled
            elif reference_patches is None:
                raise ValueError(f'{mode} requires spatial patch features')
            elif mode == 'global_avg_pool':
                projector = getattr(combining_function, '_patch_projector', None)
                feat_input = (projector(reference_patches) if projector is not None
                              else reference_patches).mean(dim=1)
            else:
                feat_input = reference_patches
            batch_predicted = combining_function(feat_input, text_features)

        predicted_features = torch.vstack((predicted_features, F.normalize(batch_predicted, dim=-1)))
        reference_names.extend(batch_reference_names)

    # Normalize index features
    index_features = F.normalize(index_features, dim=-1).float()

    # Compute distances and sort
    distances = 1 - predicted_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # Remove reference image from rankings
    reference_mask = torch.tensor(
        sorted_index_names != np.repeat(np.array(reference_names), len(index_names)).reshape(len(target_names), -1)
    )
    sorted_index_names = sorted_index_names[reference_mask].reshape(sorted_index_names.shape[0],
                                                                    sorted_index_names.shape[1] - 1)

    # Build labels vs provided ground-truth targets
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names) - 1).reshape(len(target_names), -1)
    )

    assert torch.equal(torch.sum(labels, dim=-1).int(), torch.ones(len(target_names)).int())

    if predictions_path is not None:
        if triplets is None or len(triplets) != len(target_names):
            raise ValueError('Prediction export requires one triplet per test query')
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with predictions_path.open('w', newline='', encoding='utf-8') as output:
            writer = csv.DictWriter(output, fieldnames=[
                'query_index', 'pairid', 'defect_type', 'reference_image', 'target_image',
                'caption', 'top1', 'top5', 'target_rank', 'top1_correct'])
            writer.writeheader()
            for i, triplet in enumerate(triplets):
                if (triplet['reference_image'] != reference_names[i]
                        or triplet['target_image'] != target_names[i]):
                    raise ValueError(f'Triplet order differs from evaluation order at query {i}')
                writer.writerow({
                    'query_index': i,
                    'pairid': triplet.get('pairid', ''),
                    'defect_type': triplet.get('defect_type', ''),
                    'reference_image': reference_names[i],
                    'target_image': target_names[i],
                    'caption': triplet['caption'],
                    'top1': sorted_index_names[i, 0],
                    'top5': json.dumps(sorted_index_names[i, :5].tolist()),
                    'target_rank': int(torch.argmax(labels[i].long()).item()) + 1,
                    'top1_correct': int(labels[i, 0].item()),
                })
        print(f'Saved per-query predictions to {predictions_path}')

    # Compute recalls
    recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
    recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

    return recall_at1, recall_at5, recall_at10, recall_at50


def main():
    parser = ArgumentParser()
    parser.add_argument("--combining-function", type=str, required=True,
                        help="Which combining function use, should be in ['combiner', 'sum']")
    parser.add_argument("--combiner-path", type=Path, help="path to trained Combiner")
    parser.add_argument("--projection-dim", type=int,
                        help="Combiner projection dim (inferred from checkpoint if omitted)")
    parser.add_argument("--hidden-dim", type=int,
                        help="Combiner hidden dim (inferred from checkpoint if omitted)")
    parser.add_argument("--clip-model-name", default="RN50x4", type=str,
                        help="CLIP model to use, e.g 'RN50', 'RN50x4'")
    parser.add_argument("--clip-model-path", type=Path, help="Path to the fine-tuned CLIP model")
    parser.add_argument("--transform", default="targetpad", type=str,
                        help="Preprocess pipeline, should be in ['clip', 'squarepad', 'targetpad'] ")
    parser.add_argument("--target-ratio", default=1.25, type=float, help="TargetPad target ratio")
    parser.add_argument("--clip-bs", default=32, type=int, help="Batch size during CLIP feature extraction")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers, use 0 for in-process loading")
    parser.add_argument("--save-predictions", type=Path,
                        help="Write test-query rankings and Top-1 predictions to CSV")
    parser.add_argument("--reference-feature-mode", default="auto",
                        choices=["auto", "patch_mean", "patch_max", "patch_text_attention",
                                 "cls_token", "global_avg_pool"],
                        help="Use the saved training mode by default")
    args = parser.parse_args()

    clip_model, clip_preprocess = clip.load(args.clip_model_name, device=device, jit=False)
    if args.clip_model_path:
        print('Trying to load the CLIP model')
        saved_state_dict = torch.load(args.clip_model_path, map_location=device)
        clip_model.load_state_dict(saved_state_dict["CLIP"])
        print('CLIP model loaded successfully')

    clip_model.eval()
    input_dim = clip_model.visual.input_resolution
    feature_dim = clip_model.visual.output_dim

    if args.transform == 'targetpad':
        preprocess = targetpad_transform(args.target_ratio, input_dim)
    elif args.transform == 'squarepad':
        preprocess = squarepad_transform(input_dim)
    else:
        preprocess = clip_preprocess

    # Load index features from classic test set
    classic_test_dataset = DefectCIRDataset('test', 'classic', preprocess)
    index_features, index_names = extract_index_features(classic_test_dataset, clip_model, num_workers=args.num_workers)

    # Load ground-truth target list from captions file (same order as dataset triplets)
    test_path = classic_test_dataset.data_root / 'captions' / 'cap.test.json'
    with open(test_path) as f:
        triplets = json.load(f)
    target_names = [t['target_image'] for t in triplets]

    # Prepare combining function
    if args.combining_function.lower() == 'sum':
        combining_function = element_wise_sum
    elif args.combining_function.lower() == 'combiner':
        if args.combiner_path is None:
            parser.error('--combiner-path is required for combiner evaluation')
        state_dict = torch.load(args.combiner_path, map_location=device)
        combiner_state = state_dict["Combiner"]
        projection_dim = combiner_state['text_projection_layer.weight'].shape[0]
        hidden_dim = combiner_state['combiner_layer.weight'].shape[0]
        if args.projection_dim is not None and args.projection_dim != projection_dim:
            parser.error(f'Checkpoint projection dim is {projection_dim}, not {args.projection_dim}')
        if args.hidden_dim is not None and args.hidden_dim != hidden_dim:
            parser.error(f'Checkpoint hidden dim is {hidden_dim}, not {args.hidden_dim}')
        print(f'Combiner dimensions: projection={projection_dim}, hidden={hidden_dim}')
        saved_mode = None
        for directory in (args.combiner_path.parent, args.combiner_path.parent.parent):
            metadata_path = directory / 'training_hyperparameters.json'
            if metadata_path.is_file():
                saved_mode = json.loads(metadata_path.read_text()).get('reference_feature_mode')
                break
        if saved_mode is None:
            saved_mode = ('patch_text_attention' if any(
                key.startswith('text_attention_pooler.') for key in combiner_state)
                else 'patch_mean')
        mode = saved_mode if args.reference_feature_mode == 'auto' else args.reference_feature_mode
        if mode != saved_mode:
            raise ValueError(f'Checkpoint mode is {saved_mode}; requested {mode}')
        print(f'Reference feature mode: {mode}')
        has_patch_proj = "patch_projector.weight" in combiner_state
        if mode in ('patch_max', 'patch_text_attention') and not has_patch_proj:
            raise ValueError(f'{mode} checkpoint has no trained patch projector')
        pooling = {'patch_max': 'max', 'patch_text_attention': 'text_attention'}.get(mode, 'mean')
        combiner = Combiner(feature_dim, projection_dim, hidden_dim, patch_pooling=pooling).to(device)

        if has_patch_proj:
            in_dim = combiner_state["patch_projector.weight"].shape[1]
            out_dim = combiner_state["patch_projector.weight"].shape[0]
            combiner.patch_projector = torch.nn.Linear(in_dim, out_dim).to(device)
            combiner._patch_in_dim = in_dim

        combiner.load_state_dict(combiner_state)
        combiner.eval()

        def safe_combine(image_features, text_features):
            return combiner.combine_features(image_features, text_features)

        safe_combine._fallback_to_pooled = not has_patch_proj
        safe_combine._reference_feature_mode = mode
        safe_combine._patch_projector = combiner.patch_projector
        combining_function = safe_combine
    else:
        raise ValueError("combining_function should be in ['combiner', 'sum']")

    clip_model = clip_model.float().eval()
    r1, r5, r10, r50 = eval_defect_test(combining_function, clip_model, preprocess, index_features, index_names,
                                        target_names, clip_bs=args.clip_bs,
                                        predictions_path=args.save_predictions, triplets=triplets,
                                        num_workers=args.num_workers)

    print(f"Recall@1: {r1:.3f}%")
    print(f"Recall@5: {r5:.3f}%")
    print(f"Recall@10: {r10:.3f}%")
    print(f"Recall@50: {r50:.3f}%")


if __name__ == '__main__':
    main()
