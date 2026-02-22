"""
config.py - All hyperparameters in one place.
"""

# data
N_LABELED = 30
TEST_SIZE = 0.3
RANDOM_STATE = 42

# random forest
N_ESTIMATORS = 100

# deterministic annealing (SSRF)
T_START = 1.0        # initial temperature
T_END = 0.01         # stop when T drops below this
COOLING_RATE = 0.8   # T = T * COOLING_RATE each epoch
ALPHA_DA = 3.0       # sharpening factor: p*(k|x) = p(k|x)^(alpha/T) / Z
MAX_ITER = 25        # max annealing epochs
