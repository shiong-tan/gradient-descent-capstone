"""Configuration parameters for gradient descent experiments.

This module centralizes all experiment parameters, making it easy to
adjust settings without modifying algorithm code.
"""

import numpy as np

# ============================================================================
# Reproducibility
# ============================================================================
RANDOM_SEED = 42

# ============================================================================
# Experiment Parameters
# ============================================================================
# Starting points for gradient descent experiments
INITIAL_POINTS = [-1.0, 0.5, 2.0]

# Step sizes to test for GD
GD_STEP_SIZES = [0.05, 0.10, 0.15, 0.20]

# Maximum iterations for optimization algorithms
MAX_ITERATIONS = 200

# ============================================================================
# SGD Parameters
# ============================================================================
# Constant learning rate for SGD
SGD_CONSTANT_ETA = 0.12

# Diminishing learning rate schedule parameters
SGD_DIMINISHING_ETA0 = 0.2
SGD_DIMINISHING_GAMMA = 0.02

# Gradient noise standard deviation (simulates mini-batch variance)
NOISE_STD = 0.5

# ============================================================================
# Theoretical Values (Exact)
# ============================================================================
# Global minimum: x* = 1 - 2√3/3
X_STAR = 1 - (2 * np.sqrt(3) / 3)

# Function value at global minimum: f(x*) = 3/2 - 8√3/9
F_STAR = 1.5 - (8 * np.sqrt(3) / 9)

# Local maximum: x_max = 1 + 2√3/3
X_LOCAL_MAX = 1 + (2 * np.sqrt(3) / 3)

# Kink location (non-differentiable point)
KINK_LOCATION = 3.0

# ============================================================================
# Convergence Tolerances
# ============================================================================
# Convergence tolerance for optimization
CONVERGENCE_TOL = 1e-14

# Divergence detection threshold
DIVERGENCE_THRESHOLD = 1e10

# Machine precision floor for log-scale plots
PRECISION_FLOOR = 1e-16

# ============================================================================
# Visualization Settings
# ============================================================================
# Default matplotlib style
PLOT_STYLE = "seaborn-v0_8-darkgrid"

# Figure resolution settings
FIGURE_DPI = 100
SAVEFIG_DPI = 150

# Output directory for figures
FIGURES_DIR = "figures"
