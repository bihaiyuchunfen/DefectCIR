import json
from pathlib import Path
from typing import List, Optional
import os

import PIL
import PIL.Image
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

base_path = Path(__file__).absolute().parents[1].absolute()


def get_data_root() -> Path:
    return Path(os.environ.get('DEFECTCIR_DATA_ROOT') or base_path / 'data')


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class SquarePad:
    """
    Square pad the input image with zero padding
    """

    def __init__(self, size: int):
        """
        For having a consistent preprocess pipeline with CLIP we need to have the preprocessing output dimension as
        a parameter
        :param size: preprocessing output dimension
        """
        self.size = size

    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = [hp, vp, hp, vp]
        return F.pad(image, padding, 0, 'constant')


class TargetPad:
    """
    Pad the image if its aspect ratio is above a target ratio.
    Pad the image to match such target ratio
    Repair the image which ratio is larger than target ratio.
    """

    def __init__(self, target_ratio: float, size: int):
        """
        :param target_ratio: target ratio
        :param size: preprocessing output dimension
        """
        self.size = size
        self.target_ratio = target_ratio

    def __call__(self, image):
        w, h = image.size
        actual_ratio = max(w, h) / min(w, h)
        if actual_ratio < self.target_ratio:
            return image
        scaled_max_wh = max(w, h) / self.target_ratio
        hp = max(int((scaled_max_wh - w) / 2), 0)
        vp = max(int((scaled_max_wh - h) / 2), 0)
        padding = [hp, vp, hp, vp]
        return F.pad(image, padding, 0, 'constant')


def squarepad_transform(dim: int):
    """
    CLIP-like preprocessing transform on a square padded image
    :param dim: image output dimension
    :return: CLIP-like torchvision Compose transform
    """
    return Compose([
        SquarePad(dim),
        Resize(dim, interpolation=PIL.Image.BICUBIC),
        CenterCrop(dim),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


def targetpad_transform(target_ratio: float, dim: int):
    """
    CLIP-like preprocessing transform computed after using TargetPad pad
    :param target_ratio: target ratio for TargetPad
    :param dim: image output dimension
    :return: CLIP-like torchvision Compose transform
    """
    return Compose([
        TargetPad(target_ratio, dim),
        Resize(dim, interpolation=PIL.Image.BICUBIC),
        CenterCrop(dim),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


def _extract_resize_dim(preprocess: callable) -> Optional[int]:
    """Try to infer Resize target dim from a torchvision Compose preprocess.

    Returns None if it cannot be inferred.
    """
    try:
        transp = getattr(preprocess, 'transforms', None)
        if transp is None:
            return None
        for t in transp:
            if t.__class__.__name__ == 'Resize':
                size = getattr(t, 'size', None)
                if isinstance(size, (list, tuple)):
                    return int(size[0])
                if isinstance(size, int):
                    return size
        return None
    except Exception:
        return None


class DefectCIRDataset(Dataset):
    """
       DefectCIR dataset class which manage DefectCIR data
       The dataset can be used in 'relative' or 'classic' mode:
           - In 'classic' mode the dataset yield tuples made of (image_name, image)
           - In 'relative' mode the dataset yield tuples made of:
                - (reference_image, target_image, caption, ref_label/ref_mask, tgt_label/tgt_mask) when split == train
                - (reference_name, target_name, caption, ref_label/ref_mask) when split == val
                - (reference_name, reference_image, caption) when split == test
    """

    def __init__(self, split: str, mode: str, preprocess: callable, return_masks: bool = False,
                 mask_aggregation: str = 'per_image'):
        """
        :param split: dataset split, should be in ['test', 'train', 'val']
        :param mode: dataset mode, should be in ['relative', 'classic']:
                  - In 'classic' mode the dataset yield tuples made of (image_name, image)
                  - In 'relative' mode the dataset yield tuples made of:
                        - (reference_image, target_image, caption, ref_label/ref_mask, tgt_label/tgt_mask) when split == train
                        - (reference_name, target_name, caption, ref_label/ref_mask) when split == val
                        - (reference_name, reference_image, caption) when split == test
        :param preprocess: function which preprocesses the image. [clip preprocess, square pad, target pad]
        :param return_masks: when True dataset returns mask/label with samples (compatible opt-in)
        :param mask_aggregation: 'per_image' to aggregate mask into single 0/1 label, 'pixel' to return full mask
        """
        self.preprocess = preprocess
        self.mode = mode
        self.split = split
        self.return_masks = return_masks
        self.mask_aggregation = mask_aggregation
        self.data_root = get_data_root()
        self._out_dim = _extract_resize_dim(preprocess)

        if split not in ['test', 'train', 'val']:
            raise ValueError("split should be in ['test', 'train', 'val']")
        if mode not in ['relative', 'classic']:
            raise ValueError("mode should be in ['relative', 'classic']")

        self.triplets: List[dict] = []
        with open(self.data_root / 'captions' / f'cap.{split}.json') as f:
            self.triplets = json.load(f)

        self.image_names: list = []
        with open(self.data_root / 'image_splits' / f'split.{split}.json') as f:
            self.image_names.extend(json.load(f))

        print(f"DefectCIR {split} dataset in {mode} mode initialized")

    def __getitem__(self, index):
        try:

            if self.mode == 'relative':
                image_captions = self.triplets[index]['caption']
                reference_name = self.triplets[index]['reference_image']
                target_name = self.triplets[index]['target_image']
                replaced = self.triplets[index]['_ref_replaced']

                if self.split == 'train':
                    reference_image_path = self.data_root / 'images' / f"{reference_name}.png"
                    reference_image = self.preprocess(PIL.Image.open(reference_image_path))

                    target_image_path = self.data_root / 'images' / f"{target_name}.png"
                    target_image = self.preprocess(PIL.Image.open(target_image_path))

                    if self.return_masks:
                        ref_mask = self._load_mask(target_name)
                        tgt_mask = self._load_mask(target_name)
                        if self.mask_aggregation == 'per_image':
                            ref_label = (ref_mask > 0.5).any().float()
                            tgt_label = (tgt_mask > 0.5).any().float()
                            return reference_image, target_image, image_captions, ref_label, tgt_label
                        else:
                            return reference_image, target_image, image_captions, ref_mask, tgt_mask

                    return reference_image, target_image, image_captions

                elif self.split == 'val':
                    reference_image_path = self.data_root / 'images' / f"{reference_name}.png"
                    reference_image = self.preprocess(PIL.Image.open(reference_image_path))
                    if self.return_masks:
                        ref_mask = self._load_mask(target_name)
                        if self.mask_aggregation == 'per_image':
                            ref_label = (ref_mask > 0.5).any().float()
                            return reference_name, target_name, image_captions, reference_image, ref_label
                        else:
                            return reference_name, target_name, image_captions, reference_image, ref_mask

                    return reference_name, target_name, image_captions, reference_image

                elif self.split == 'test':
                    reference_image_path = self.data_root / 'images' / f"{reference_name}.png"
                    reference_image = self.preprocess(PIL.Image.open(reference_image_path))
                    if self.return_masks:
                        ref_mask = self._load_mask(target_name)
                        if self.mask_aggregation == 'per_image':
                            ref_label = (ref_mask > 0.5).any().float()
                            return reference_name, target_name, image_captions, reference_image, ref_label
                        else:
                            return reference_name, target_name, image_captions, reference_image, ref_mask

                    return reference_name, reference_image, image_captions

            elif self.mode == 'classic':
                image_name = self.image_names[index]
                image_path = self.data_root / 'images' / f"{image_name}.png"
                image = self.preprocess(PIL.Image.open(image_path))
                if self.return_masks:
                    mask = self._load_mask(image_name)
                    if self.mask_aggregation == 'per_image':
                        label = (mask > 0.5).any().float()
                        return image_name, image, label
                    return image_name, image, mask
                return image_name, image

            else:
                raise ValueError("mode should be in ['relative', 'classic']")
        except Exception as e:
            print(f"[Dataset ERROR] index={index}, error={e}")
            raise

    def __len__(self):
        if self.mode == 'relative':
            return len(self.triplets)
        elif self.mode == 'classic':
            return len(self.image_names)
        else:
            raise ValueError("mode should be in ['relative', 'classic']")

    def _load_mask(self, image_name: str):
        """Load mask for given image name.

        Expected mask path relative to the dataset root: masks/{image_name}.png
        Returns a float tensor (1, H, W) with values in [0,1]. If no mask found returns zero tensor.
        """
        mask_path = self.data_root / 'masks' / f"{image_name}.png"
        if 'ref_' in mask_path.name:
            mask_path = mask_path.parent / mask_path.name.replace('ref_', 'tgt_')
        try:
            if not mask_path.exists():
                print(f"mask path {mask_path} is not existed!")
                if self._out_dim is not None:
                    import torch
                    return torch.zeros((1, self._out_dim, self._out_dim), dtype=torch.float32)
                import torch
                return torch.zeros((1, 1, 1), dtype=torch.float32)
            m = PIL.Image.open(mask_path).convert('L')
            if self._out_dim is not None:
                m = m.resize((self._out_dim, self._out_dim), resample=PIL.Image.NEAREST)
            m_t = F.to_tensor(m)
            m_t = (m_t > 0.05).float()
            return m_t
        except Exception:
            import torch
            if self._out_dim is not None:
                return torch.zeros((1, self._out_dim, self._out_dim), dtype=torch.float32)
            return torch.zeros((1, 1, 1), dtype=torch.float32)
