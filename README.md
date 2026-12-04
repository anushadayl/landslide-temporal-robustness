# Temporal Misalignment Robustness in Satellite Landslide Detection

Research project examining how temporal offsets affect ConvGRU landslide segmentation on Sentinel-2 sequences, and whether temporal-shift augmentation can reduce the effect.

> **Conference status:** submitted; decision pending. This repository shares a concise project summary and data-independent analysis utilities. It does not include the submitted manuscript, private correspondence, satellite imagery, pretrained weights, or raw per-example prediction arrays.

## Study summary

- **Data:** S12LS-LD subset of Sen12Landslides; 15-frame, 11-channel Sentinel-2 sequences at 128 × 128 pixels.
- **Models:** matched ConvGRU fine-tuning runs initialized from the same baseline checkpoint, seed 42, learning rate 1e-4, batch size 4, and 100 fine-tuning mini-batches. The treatment adds temporal shifts up to ±2 with probability 0.75; the control does not.
- **Evaluation:** identical paired subset of 178 test samples, evaluated at shifts −3 through +3; 2,000 paired bootstrap resamples per shift. The mask is held fixed as input sequences are shifted with edge replication.

| Shift | Control F1 | Augmented F1 | Δ F1 | 95% paired bootstrap CI |
|---:|---:|---:|---:|---:|
| −3 | 0.4199 | 0.4205 | +0.0006 | [−0.0047, +0.0062] |
| −2 | 0.4554 | 0.4540 | −0.0015 | [−0.0062, +0.0032] |
| −1 | 0.4672 | 0.4681 | +0.0008 | [−0.0045, +0.0074] |
| 0 | 0.4809 | 0.4806 | −0.0002 | [−0.0047, +0.0051] |
| +1 | 0.4592 | 0.4649 | +0.0058 | [+0.0015, +0.0103] |
| +2 | 0.3971 | 0.4108 | +0.0137 | [+0.0093, +0.0181] |
| +3 | 0.2835 | 0.3007 | +0.0172 | [+0.0132, +0.0213] |

The clearest gains occur at positive shifts +2 and +3. The +1 comparison passes Holm correction but not Bonferroni correction; +2 and +3 pass both. No shift-0 or negative-shift comparison showed a statistically supported difference. At +3, augmentation recovers about 8.7% of the control model's F1 decrease from shift 0, so the result is partial mitigation rather than shift invariance.

## Repository contents

- `temporal_robustness.py`: edge-replicated sequence shifting and paired percentile-bootstrap confidence intervals, implemented independently of the original training code.
- `results.csv`: reported primary comparison table.

## Reproducing the study

This repository alone does **not** reproduce model training or the reported predictions. To rerun the full experiment, obtain the Sen12Landslides/S12LS-LD data, the upstream ConvGRU implementation and baseline checkpoint, and the exact saved model outputs / evaluation environment used in the study. Those artifacts are intentionally not redistributed here. The paper describes the protocol and reports the primary results.

Install the helper dependency:

```bash
python -m pip install -r requirements.txt
```

Example utilities:

```python
import numpy as np
from temporal_robustness import paired_bootstrap_ci, shift_sequence

sequence = np.zeros((15, 11, 128, 128), dtype=np.float32)
shifted = shift_sequence(sequence, shift=2)  # (15, 11, 128, 128)
delta, lower, upper = paired_bootstrap_ci(np.array([0.02, -0.01, 0.03]))
```

## Limitations

The reported experiment uses one architecture, one dataset and one training seed; evaluates 178 paired examples rather than the full test split; and fine-tunes for 100 mini-batches. The bootstrap reflects variation across paired samples, not variation across training runs. Synthetic sequence shifts are a controlled proxy for timing mismatch, not a direct estimate of real event-date error. Event-confidence metadata was not used as an input, loss weight or evaluation variable. Conclusions should not be generalized beyond this protocol without further experiments.

## Citation and status

The manuscript is under conference review; no acceptance is claimed. If you would like to cite this work, please contact the author for the appropriate citation after the review process. The Sen12Landslides dataset is a separate resource and must be obtained under its own terms.