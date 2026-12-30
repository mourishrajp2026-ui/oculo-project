# Oculo five-label classification: DenseNet121 and ViT-B/16

## 1. Sources

| What | Link |
|---|---|
| Original code (commit `7583b3b`) | https://github.com/Sri-Kanchi-Kamakoti-Medical-Trust/Oculo |
| Project page | https://sri-kanchi-kamakoti-medical-trust.github.io/Oculo/ |
| Dataset | https://huggingface.co/datasets/SankaraEyeHospital/Oculo |
| Paper (MICCAI 2026) | https://link.springer.com/chapter/10.1007/978-3-032-38470-6_20 |
| torchvision DenseNet121 | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.densenet121.html |
| timm ViT-B/16 weights | https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k |
| Papers | DenseNet arXiv:1608.06993, ViT arXiv:2010.11929, Focal loss arXiv:1708.02002, Grad-CAM arXiv:1610.02391 |

The comparison below is against the repository **code**. I did not read the full paper. The repository has an MIT `LICENSE` file; keep attribution, and check the dataset's own terms.

## 2. Original versus this code

### Kept the same

- Crop (top 20%, bottom 6%, left 9%, right 20%), then 512×512 Lanczos resize.
- Augmentations, their order and values, and ImageNet mean/std.
- ViT resizes the same 512 px images to 224 px at load time.
- Focal loss, γ=2, with the normalized class weight.
- AdamW 1e-4, weight decay 1e-4, cosine schedule to 1e-6 stepped once per epoch.
- Batch 8, 50 epochs, patience 7 on **validation loss**, mixed precision, seed 42 by default.
- Threshold 0.5 unless `--tune-thresholds` (tuned on validation only).
- Fixed train/val/test split (1222 / 163 / 245).

### Changed, and why

| Original | Here | Reason |
|---|---|---|
| No DenseNet121 (EfficientNet-B0, ResNet50, VGG-19-BN, ViT-B/16) | torchvision DenseNet121 added | Your requirement. Its results are **your extension**, not a reproduction. |
| Label order VDE, AC, ME, RD, ML | VDE, ME, RD, ML, AC | Your order. Don't mix checkpoints or CSV columns between the two. |
| Columns chosen with `--exclude-classes` | Five labels fixed | Simpler. The default original run would train eight. |
| Missing images only warn | Stops with an error | Protects GPU hours. |
| Best weights held in memory, saved at end | Saved on each improvement, plus `last.pt` | Survives a Kaggle disconnect. |
| No resume or time limit | `--resume`, `--max-hours` | Protects your 30 hours. |
| `pytorch-grad-cam` with `BinaryClassifierOutputTarget(cls_idx)` | Small built-in Grad-CAM | See below. |

**The Grad-CAM problem.** That target class expects 0 or 1, not a label index. With five outputs it returns a vector, so backpropagation raises an error, which the original script catches and prints. With one output (single-task), category 0 flips the sign. I checked this with grad-cam 1.5.7; other versions may behave differently. It does not affect training or metrics.

### Two things that are easy to get wrong

**Class weights.** The original does not use `BCEWithLogitsLoss(pos_weight=...)` for focal loss. It computes `negatives / positives` on the training set, rescales the five values to average 1, and multiplies the **whole** loss for that label, positives and negatives alike.

| Label | neg/pos | weight used |
|---|---|---|
| vitreous_dot_echo | 2.21 | 0.25 |
| membranous_echo | 3.81 | 0.44 |
| retinal_detachment | 7.79 | 0.89 |
| mass_lesion | 13.21 | 1.51 |
| abnormal_contour | 16.71 | 1.91 |

So this mainly shifts attention between labels. It does not specifically boost positive cases.

**ViT normalization.** These timm weights were trained with mean/std 0.5, and were pretrained on ImageNet-21k, then fine-tuned on ImageNet-1k. Oculo still uses the ImageNet mean/std, and so does this code. Report this in your write-up.

## 3. What the code does, step by step

1. **Preprocess:** removes the screen borders and saves 512 px copies. Run once.
2. **Dataset:** returns an image, five 0/1 values and the image ID. Only training images are randomly altered.
3. **Loss:** focal loss gives less importance to examples the model already gets right.
4. **Model:** the full ImageNet-pretrained network, with its last layer replaced by five outputs (logits). `sigmoid` turns each into its own probability, so they need not add to 1.
5. **Training:** predict, measure the error, compute gradients, update the weights.
6. **Validation:** the same without updating. The lowest validation loss decides the best checkpoint and early stopping.
7. **Test:** run once with the best checkpoint.
8. **Grad-CAM:** colours the areas that raised a label's score.

## 4. Running on Kaggle

Choose a **T4** GPU (recent PyTorch builds may not support the P100). Keep the accelerator **off** for steps 1 and 2, so they cost no GPU time. Set `RAW` and `REPO` to your own paths.

```bash
pip install -q --no-deps timm==1.0.27     # leaves Kaggle's torch untouched

# 1. CPU: preprocess once, then save the folder as a Kaggle Dataset
python oculo_train.py preprocess --src $RAW --dst /kaggle/working/images

# 2. CPU: check data and one full-size step for each model
python oculo_train.py preflight --model densenet121 --images /kaggle/working/images --splits $REPO/splits
python oculo_train.py preflight --model vit_b_16   --images /kaggle/working/images --splits $REPO/splits

# 3. GPU: train (repeat with --model vit_b_16)
python oculo_train.py train --model densenet121 --images /kaggle/working/images \
    --splits $REPO/splits --out /kaggle/working/results --max-hours 3

# after an interruption: same command plus --resume

# 4. Explain chosen test images
python oculo_train.py explain --model densenet121 --images /kaggle/working/images \
    --checkpoint /kaggle/working/results/densenet121_seed42/best_model.pt \
    --ids 5 12 --out /kaggle/working/cam
```

Replace `5 12` with IDs from `test_predictions.csv`. Don't run `preprocess` on images that are already cropped.

**Downloads.** The first training run downloads ImageNet weights once. To avoid that, attach the weight file and pass `--weights /kaggle/input/.../file`. Use torchvision's `densenet121-a639ec97.pth`, or the `.safetensors` file from the timm link.

**Persistence.** `/kaggle/working` is lost unless you save a version or download it. To resume in a new session, copy the run folder back first. The checkpoints take about 1.4 GB for ViT and much less for DenseNet.

## 5. Outputs

In `results/<model>_seed42/`:

- `best_model.pt`, `last.pt`, `history.csv`
- `metrics.json`: for each label, accuracy, precision, recall, specificity, F1, AUROC, AP, support, threshold and TP/TN/FP/FN, plus macro averages
- `test_predictions.csv`: truth, probability and prediction for each image

Report F1, recall and AP alongside accuracy. A model that always says "no" for abnormal contour would still be about 94% accurate on the test set (14 positives in 245).

## 6. GPU memory and time

These are **unmeasured rough estimates** for one T4.

| Model | Peak memory, batch 8 | One seed, all 50 epochs |
|---|---|---|
| DenseNet121, 512 px | 4–7 GB | 0.7–1.5 h |
| ViT-B/16, 224 px | 2–4 GB | 0.3–0.8 h |

Each epoch prints the real peak memory and the worst-case time left, so trust that over the table. The original reports the mean of seeds 0–4. Run `--seed 0` for both models first, then add seeds 1–4 if the measured time allows. Say how many seeds you used.

If memory runs out, lowering `--batch-size` changes the protocol (and DenseNet's batch normalization), so report it.

## 7. Explainability limits

- DenseNet uses the last normalization layer (16×16 map). ViT uses the last block's first normalization, with the CLS token removed (14×14 map).
- Each map is scaled on its own, so a strong-looking colour can appear for a label with near-zero probability. Read it with the printed probability.
- A heatmap is not proof of a lesion. Ask a clinician before making claims from it.

## 8. What was tested

On CPU with PyTorch 2.5.1, torchvision 0.20.1 and timm 1.0.27:

- Loss, transforms, preprocessing and metrics matched the original functions.
- Both full models passed one forward and backward step.
- Both ran train, stop, resume, evaluate and Grad-CAM on **synthetic random images**.
- Local weight loading worked with random weights in the expected format.

**Not tested:** the real images, the real ImageNet downloads, a GPU or mixed precision, and Kaggle itself. Synthetic scores mean nothing.
