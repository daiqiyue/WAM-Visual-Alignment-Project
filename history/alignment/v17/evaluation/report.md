# v17 fixed-recipe seed replication

Training-seed replication on the same exposed40 development cases; known augmentation families, not a formal or full LIBERO-Plus result

| Seed | Model | Clean | OOD | Light | Background | Sensor |
|---|---|---:|---:|---:|---:|---:|
| 0 | native_official_aug | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| 0 | native_official_memory | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| 1 | native_official_aug | 9/10 (90.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| 1 | native_official_memory | 10/10 (100.0%) | 20/30 (66.7%) | 9/10 (90.0%) | 6/10 (60.0%) | 5/10 (50.0%) |
| 2 | native_official_aug | 10/10 (100.0%) | 19/30 (63.3%) | 9/10 (90.0%) | 5/10 (50.0%) | 5/10 (50.0%) |
| 2 | native_official_memory | 10/10 (100.0%) | 20/30 (66.7%) | 9/10 (90.0%) | 5/10 (50.0%) | 6/10 (60.0%) |
| pooled | native_official_aug | 29/30 (96.7%) | 55/90 (61.1%) | 26/30 (86.7%) | 16/30 (53.3%) | 13/30 (43.3%) |
| pooled | native_official_memory | 29/30 (96.7%) | 61/90 (67.8%) | 27/30 (90.0%) | 17/30 (56.7%) | 17/30 (56.7%) |

Three training seeds on the same40 cases are not120 independent physical cases; exposed selection remains development. No automatic extension or reserved140 execution.

All paired gains AND losses are retained in paired_cases.csv. Real520 failures are not rerun to improve scores.

[
  {
    "training_seed": 0,
    "group": "Clean",
    "cases": 10,
    "difference_pp": -10.0,
    "gains": [],
    "losses": [
      "seed0:clean_case009"
    ]
  },
  {
    "training_seed": 0,
    "group": "OOD",
    "cases": 30,
    "difference_pp": 10.0,
    "gains": [
      "seed0:plus_case018",
      "seed0:plus_case020",
      "seed0:plus_case026"
    ],
    "losses": []
  },
  {
    "training_seed": 0,
    "group": "Light",
    "cases": 10,
    "difference_pp": 10.0,
    "gains": [
      "seed0:plus_case018"
    ],
    "losses": []
  },
  {
    "training_seed": 0,
    "group": "Background",
    "cases": 10,
    "difference_pp": 0.0,
    "gains": [],
    "losses": []
  },
  {
    "training_seed": 0,
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 20.0,
    "gains": [
      "seed0:plus_case020",
      "seed0:plus_case026"
    ],
    "losses": []
  },
  {
    "training_seed": 1,
    "group": "Clean",
    "cases": 10,
    "difference_pp": 10.0,
    "gains": [
      "seed1:clean_case006"
    ],
    "losses": []
  },
  {
    "training_seed": 1,
    "group": "OOD",
    "cases": 30,
    "difference_pp": 6.666666666666667,
    "gains": [
      "seed1:plus_case016",
      "seed1:plus_case020",
      "seed1:plus_case027"
    ],
    "losses": [
      "seed1:plus_case018"
    ]
  },
  {
    "training_seed": 1,
    "group": "Light",
    "cases": 10,
    "difference_pp": 0.0,
    "gains": [
      "seed1:plus_case027"
    ],
    "losses": [
      "seed1:plus_case018"
    ]
  },
  {
    "training_seed": 1,
    "group": "Background",
    "cases": 10,
    "difference_pp": 10.0,
    "gains": [
      "seed1:plus_case016"
    ],
    "losses": []
  },
  {
    "training_seed": 1,
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 10.0,
    "gains": [
      "seed1:plus_case020"
    ],
    "losses": []
  },
  {
    "training_seed": 2,
    "group": "Clean",
    "cases": 10,
    "difference_pp": 0.0,
    "gains": [],
    "losses": []
  },
  {
    "training_seed": 2,
    "group": "OOD",
    "cases": 30,
    "difference_pp": 3.3333333333333335,
    "gains": [
      "seed2:plus_case020",
      "seed2:plus_case025"
    ],
    "losses": [
      "seed2:plus_case007"
    ]
  },
  {
    "training_seed": 2,
    "group": "Light",
    "cases": 10,
    "difference_pp": 0.0,
    "gains": [],
    "losses": []
  },
  {
    "training_seed": 2,
    "group": "Background",
    "cases": 10,
    "difference_pp": 0.0,
    "gains": [
      "seed2:plus_case025"
    ],
    "losses": [
      "seed2:plus_case007"
    ]
  },
  {
    "training_seed": 2,
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 10.0,
    "gains": [
      "seed2:plus_case020"
    ],
    "losses": []
  },
  {
    "training_seed": "pooled",
    "group": "Clean",
    "cases": 30,
    "difference_pp": 0.0,
    "gains": [
      "seed1:clean_case006"
    ],
    "losses": [
      "seed0:clean_case009"
    ]
  },
  {
    "training_seed": "pooled",
    "group": "OOD",
    "cases": 90,
    "difference_pp": 6.666666666666667,
    "gains": [
      "seed0:plus_case018",
      "seed0:plus_case020",
      "seed0:plus_case026",
      "seed1:plus_case016",
      "seed1:plus_case020",
      "seed1:plus_case027",
      "seed2:plus_case020",
      "seed2:plus_case025"
    ],
    "losses": [
      "seed1:plus_case018",
      "seed2:plus_case007"
    ]
  },
  {
    "training_seed": "pooled",
    "group": "Light",
    "cases": 30,
    "difference_pp": 3.3333333333333335,
    "gains": [
      "seed0:plus_case018",
      "seed1:plus_case027"
    ],
    "losses": [
      "seed1:plus_case018"
    ]
  },
  {
    "training_seed": "pooled",
    "group": "Background",
    "cases": 30,
    "difference_pp": 3.3333333333333335,
    "gains": [
      "seed1:plus_case016",
      "seed2:plus_case025"
    ],
    "losses": [
      "seed2:plus_case007"
    ]
  },
  {
    "training_seed": "pooled",
    "group": "Sensor",
    "cases": 30,
    "difference_pp": 13.333333333333334,
    "gains": [
      "seed0:plus_case020",
      "seed0:plus_case026",
      "seed1:plus_case020",
      "seed2:plus_case020"
    ],
    "losses": []
  }
]
