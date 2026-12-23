# DefectCIR dataset release

## Contents

- `images/ref_*.png` contains the diffusion-restored reference images used by the paper. The original defective 3CAD images serve as the retrieval targets.
- `captions/` contains the paper's triplets and text descriptions. `image_splits/` contains the corresponding retrieval galleries.
- `meta/3cad_sources.json` is keyed by DefectCIR target ID. Each record identifies its split and selected reference, the 3CAD source image used to generate that reference, and the 3CAD paths for the target image and mask. The paths are relative to the extracted 3CAD directory.

The original split has 6,911 training, 1,481 validation, and 1,482 test queries. It contains 14 pairs of identical target images across splits.

## Download the reference images

Download [`DefectCIR-references.zip` from Google Drive](https://drive.google.com/file/d/1OmVnJKFhwZPpTnb-5jLTu9cVUQe64c1N/view?usp=sharing). The archive contains 9,874 diffusion-restored reference images.

Extract the archive and move the extracted `DefectCIR-references/images/` folder next to this README. The resulting paths should look like `images/ref_0001.png` and `images/ref_0002.png`. Then follow the 3CAD reconstruction steps below to add the target images and masks.

## Reconstruct targets and masks

Download the English-label version of [3CAD](https://github.com/ShuCvlab/3CAD/blob/main/train_utils/toolbox/datasets/README.md) from its official source. Extract it so that the product directories are directly inside the 3CAD directory.

From this directory, run:

```bash
python -m pip install Pillow==11.1.0
python reconstruct_3cad.py --3cad-root /path/to/3CAD
```

The script creates `images/tgt_*.png` and `masks/tgt_*.png`. Set `DEFECTCIR_DATA_ROOT` to this directory before running the [DefectCIR training or evaluation code](../README.md#train-and-validate).

## Citation

If you use the benchmark, cite [DefectCIR](../CITATION.cff) and the [3CAD paper](https://arxiv.org/abs/2502.05761).
