## Table I - throughput

| configuration | steps | resolution | wall (s) | s / step |
| :--- | ---: | :--- | ---: | ---: |
| ft_sc | 400 | 256x512 | 1138 | 2.84 |
| ft_sc_scratch | 400 | 256x512 | 1192 | 2.98 |
| ft_mc | 400 | 256x512 | 508 | 1.27 |
| ft_mc_scratch | 400 | 256x512 | 514 | 1.28 |

## Table II - zero-shot

| model | resolution | nRMSE first-20 | zero predictor |
| :--- | :--- | ---: | ---: |
| SC zero-shot | ? | 0.4539 | 1.0 |

_The paper reports no zero-shot number; nRMSE is on a 0-1 scale where the zero predictor is 1.0 by Eq. 4._

## Table III - fine-tune factorial

| representation | initialisation | nRMSE first-20 | gain vs scratch |
| :--- | :--- | ---: | ---: |
| SC | pretrained | 0.3229 | 39.36% |
| SC | scratch | 0.5324 | - |
| MC | partially pretrained | 0.4987 | 10.71% |
| MC | scratch | 0.5585 | - |

**SC/MC gain ratio: 3.68x** (paper 4.41x). MC is partially pretrained: input conv and output projection expanded 2->4, +58,400 params (0.176% of 33.19M).

## Table IV - euler extension (X2, never-seen channel set)

| representation | initialisation | nRMSE first-20 (mean) | +/- | gain |
| :--- | :--- | ---: | ---: | ---: |
| SC | pretrained | 0.5353 | 0.0000 | 23.89% |
| SC | scratch | 0.7034 | 0.0000 | - |
| MC | partially pretrained | 1.1291 | 0.0000 | -44.88% |
| MC | scratch | 0.7793 | 0.0000 | - |

**euler gains: SC 23.89%, MC -44.88%; the SC/MC gain ratio is undefined (MC gain is not positive, so the SC/MC gain ratio has no meaning).** C1 SC < MC: True. 256x256, 400 steps, accum 4, lr 5e-6; MC expanded 2->5 (+87,600 params, D7/D9).
