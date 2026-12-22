# DefectCIR

DefectCIR trains a Combiner to retrieve a target defect image from a reference image and a text description. The Base model uses the original CLIP RN50x4 encoder. The CIRR-initialized variant uses a CIRR-fine-tuned RN50x4 checkpoint. Combiner training freezes the encoder in both cases.

## Paper

**DefectCIR: Benchmarking and Defect-Aware Learning for Industrial Composed Image Retrieval (ChinaMM 2026)**

Liqun Ma, Guangyu Gao (corresponding author), and Yukun An.

Accepted for publication in *Multimedia Systems*.

Citation metadata is available in [CITATION.cff](CITATION.cff).

## Environment

The release was checked with Python 3.10.19, PyTorch 2.6.0, and torchvision 0.21.0. Install the PyTorch build for your hardware before installing the remaining dependencies. The CUDA 12.4 build used for the local checks can be installed with these commands. A compatible GPU and NVIDIA driver are required for CUDA execution.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Dataset

Set `DEFECTCIR_DATA_ROOT` to an existing copy of DefectCIR. The original paper split has 6,911 training pairs, 1,481 validation queries, and 1,482 test queries. All three stages read the `caption` field.

```text
DefectCIR/
  captions/cap.{train,val,test}.json
  image_splits/split.{train,val,test}.json
  images/<image_id>.png
```

```bash
export DEFECTCIR_DATA_ROOT=/path/to/DefectCIR
```

## Train and validate

This command uses the Base run's recorded hyperparameters and a fixed seed. Validation runs during training and writes Recall@1, @5, @10, and @50 to `validation_metrics.csv`. The script also writes training losses and the run configuration. For the CIRR-initialized variant, add `--clip-model-path /path/to/tuned_clip_arithmetic.pt`.

```bash
python src/combiner_train.py \
  --clip-model-name RN50x4 --projection-dim 2560 --hidden-dim 4096 \
  --combiner-lr 2e-5 --batch-size 1024 --clip-bs 32 --num-epochs 120 \
  --transform targetpad --target-ratio 1.25 --reference-feature-mode patch_mean \
  --validation-frequency 10 --seed 42 --deterministic --save-training --save-best
```

## Evaluate saved weights

Use the Base or CIRR-initialized Combiner checkpoint with its corresponding CLIP encoder. For the CIRR-initialized variant, add the same `--clip-model-path` argument as above.

```bash
python src/eval_defect_test.py \
  --combining-function combiner --combiner-path /path/to/combiner_arithmetic.pt \
  --clip-model-name RN50x4 --transform targetpad --target-ratio 1.25 \
  --save-predictions results/test_predictions.csv
```

The evaluation writes one row per query. The `caption` column contains the exact text passed to CLIP.

## License

The source code in this repository is licensed under the MIT License. Portions of the implementation are adapted from [CLIP4Cir](https://github.com/ABaldrati/CLIP4Cir). The upstream copyright notice and MIT license text are preserved in [LICENSE](LICENSE).
