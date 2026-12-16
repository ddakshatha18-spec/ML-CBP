# Person 3 — Pipeline and Evaluation

## Implemented

- Deterministic patient-level five-fold split generation for the 111-image
  LUTSeg training partition. The official 30-image validation partition
  remains separate.
- PyTorch/PIL fold dataset loader with nearest-neighbour mask resizing,
  ignore-label handling, and training-only augmentation.
- Six-class U-Net training runner with configurable fold, seed, device,
  epochs, batch size, and optional batch limits for smoke tests.
- Pixel-level segmentation metrics, including per-class Dice/IoU and
  foreground tissue macro Dice.
- Clinician-agreement evaluator for the 46-image, five-clinician gold subset.
  It computes 460 pairwise comparisons and reproduces all 460 released
  pairwise wound Dice values with maximum absolute difference 0.0.
- Two-stage inference decomposition: stage 1 estimates wound localization
  from summed foreground probability; stage 2 assigns one of five tissue
  classes inside the localized region.

## Important methodological distinction

The two-stage inference wrapper currently uses one six-class segmentation
model. Its wound-localization output is derived from the model's foreground
probabilities. It is not a separately trained binary wound-localization
network. Training and validating an independent localization model remains
future work.

## Dataset and split protocol

LUTSeg contains 141 images from 39 pseudonymized patients: 111 training
images from 34 patients and 30 official validation images from 5 patients.
The five-fold cross-validation splits are patient-level and are generated
only from the 111-image training partition. The official validation set
must not be mixed into cross-validation folds.

## Clinician agreement

The gold-standard subset contains 46 images annotated by five clinicians.
There are 10 unique clinician pairs per image, giving 460 comparisons.
The evaluator's binary wound Dice matches the released pairwise CSV exactly
(maximum absolute difference 0.0).

The released pairwise Dice is binary wound-mask agreement. Tissue Dice is
computed separately from the per-clinician tissue masks and must not be
described as the published pairwise wound Dice.

The Other tissue class is extremely rare and is absent from some raters'
annotations. Interpret its scores alongside per-class support.

## Experiment status

A one-epoch, two-batch-per-phase run was used as a pipeline smoke test.
It verifies that data loading, forward/backward passes, validation, and
checkpoint writing work on the available device. It is not a completed
training fold and must not be reported as a cross-validation result.

Full five-fold training, repeated seeds, external evaluation, GAN
augmentation, and the eight-configuration ablation study have not been
completed unless separate full-run result files are produced. No
performance gains are claimed for these unrun experiments.

## Reproducibility

Generate folds:

    python3 -m src.person3.cv_splits

Run a smoke test:

    python3 -m src.person3.train_cv --fold 1 --epochs 1 --batch-size 2 --image-size 256 --seed 42 --device mps --max-train-batches 2 --max-val-batches 2

Run a complete fold without batch limits:

    python3 -m src.person3.train_cv --fold 1 --epochs 30 --batch-size 2 --image-size 256 --seed 42 --device mps

Repeat for all five folds and the required seeds before reporting
cross-validation means and standard deviations.
