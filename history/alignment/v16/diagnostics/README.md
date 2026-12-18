# Fixed exposure annotation: use exposure_revision1/

The authoritative all40 case mapping is `exposure_revision1/fixed_case_training_exposure.json` and `.csv`.

The original CPU-only annotation incorrectly described the development scenes/trajectories as held out. The original308/71 episode train/validation split is independent, but that does not establish physical-start or scene disjointness of the old exposed development cases. Both use the same ten task scenes. The revised annotation explicitly leaves development physical-start disjointness unverified. No model outcome was used, no case changed, no policy/source/checkpoint or trial was changed; all original artifacts and source hashes are retained.

Optical family/severity counts are unchanged: Gaussian1, zoom3, fog5, glass1, motion0. All ten sensor case cells exist in the admitted planned5000 cache. This is known-family/known-severity development, not unseen-family evaluation or full LIBERO-Plus.
