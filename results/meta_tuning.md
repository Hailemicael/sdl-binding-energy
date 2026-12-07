# Inner-loop selection for few-shot adaptation

Run on the SKEMPI **validation** complexes (23 tasks), seed 0, k = 3, with no
meta-training (`--meta-iters 0`). Every arm starts from the same stage-1
fine-tuned checkpoint `best_antisym_lam0.0_k3_seed0.pt`, adapts on the same
3 support sequences per complex, and is scored on the same query pairs. No
test complex was scored during this selection.

Command shape:

    python src/meta.py --target skempi --labels-per-group 3 --seed 0 \
        --meta-iters 0 --eval-split val --arms ft,ft_noad \
        --inner-opt <opt> --inner-lr <lr> --inner-steps <n> [--inner-head-only]

`ft_noad` is the same checkpoint with no adaptation, and scores
**rho = +0.056** in every row below, by construction.

| inner optimiser | lr | steps | scope | support loss | query rho | gain | improved |
|---|---|---|---|---|---|---|---|
| SGD  | 1e-4 | 5  | all 35M | — | +0.057 | +0.001 | 8/23 |
| SGD  | 1e-4 | 20 | all 35M | — | +0.057 | +0.002 | 8/23 |
| SGD  | 1e-3 | 5  | all 35M | — | +0.058 | +0.002 | 10/23 |
| SGD  | 1e-3 | 20 | all 35M | 3.22 → 2.58 | +0.030 | −0.026 | 12/23 |
| Adam | 1e-3 | 20 | all 35M | 3.22 → 0.73 | +0.066 | +0.010 | 12/23 |
| Adam | 1e-2 | 50 | all 35M | 3.18 → 2.47 | +0.020 | −0.036 | 15/23 |
| **Adam** | **1e-3** | **50** | **head only** | **3.18 → 0.58** | **+0.198** | **+0.142** | **19/23** |

## Reading

The support-loss column is what makes this interpretable rather than a blind
grid search. Two failure modes are visible and they are different:

- **SGD at 1e-4** barely moves the support loss. The inner loop is not
  learning, so a near-zero gain says nothing about few-shot adaptation. This
  was the original configuration, and its +0.001 gain was a bug, not a result.
- **Adam at 1e-2** also fails to fit the support set (3.18 → 2.47) despite a
  large step size: it overshoots. The gain is negative.
- **Adam at 1e-3 over all 35M parameters** does fit the support set
  (3.22 → 0.73) yet gains almost nothing on the query. Fitting 35M parameters
  to the 6 ordered pairs that k = 3 provides damages the encoder as fast as it
  helps the head.
- **Restricting the inner loop to the antisymmetric head** fits the support
  set best (3.18 → 0.58) and is the only configuration that clearly improves
  held-out ranking: +0.142, better on 19 of 23 complexes.

The mechanism is parameter count against label count. Six pairs can specify a
small head; they cannot specify an encoder.

## What was fixed as a result

`src/meta.py` gained `--inner-opt {sgd,adam}` and `--inner-head-only`, and the
inner loop now returns a (first, last) support-loss trace so a broken inner
loop can be told apart from one that works and does not generalise. The
fine-tuned checkpoint is also loaded *before* meta-training, so Reptile and
the baseline share an encoder and the comparison is about the initialisation.

Selected for all test-split runs: **Adam, lr 1e-3, 50 steps, head only**
(`scripts/sweep_meta.sh`).
