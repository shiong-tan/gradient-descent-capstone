"""Gradient Descent Capstone: Modular implementation.

This package provides a clean, modular implementation of gradient descent
and stochastic gradient descent for educational purposes.

Modules:
    config: Experiment parameters and constants
    functions: Mathematical function definitions (f, g, gradients)
    optimizers: GD and SGD implementations
    visualization: Plotting functions for analysis
"""

from . import config
from . import functions
from . import optimizers
from . import visualization

__version__ = "1.0.0"
__all__ = ["config", "functions", "optimizers", "visualization"]
