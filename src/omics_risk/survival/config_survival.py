# 00_config.py
import numpy as np

# Filtrage non-supervisé (à appliquer DANS chaque fold train)
MIN_COUNTS = 10          # seuil “expression”
MIN_SAMPLES_PROP = 0.20  # le gène doit être exprimé (>= MIN_COUNTS) dans au moins 20% des patients du train
TOP_VAR_GENES = 2000     # garde les N plus variables (sur le train)
USE_LOG1P = True         # log2(count+1)

# Nested CV
OUTER_FOLDS = 2
INNER_FOLDS = 2
REPEATS = 5  # répétitions de la CV externe pour stabiliser

# Elastic net Cox (sksurv)
L1_RATIOS = [0.1, 0.5, 0.9]  # 0.1 ~ ridge-ish, 0.9 ~ lasso-ish
ALPHAS = np.logspace(-3, 1, 30)  # “lambda” (force de pénalisation)
RANDOM_STATE = 42
