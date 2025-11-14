# Gradient Descent Capstone: From Calculus to Algorithms

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/gradient-descent-capstone/blob/main/gradient_descent_capstone.ipynb)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A capstone project demonstrating gradient descent (GD) and stochastic gradient descent (SGD) optimization on a non-smooth function. This project showcases both theoretical understanding and practical software engineering principles.

---

## 📖 Overview

This project implements and analyzes gradient descent algorithms on a 1D optimization problem that demonstrates key challenges in machine learning optimization:

$$
f(x) = |g(x)| + \frac{1}{2}x, \quad g(x) = \frac{1}{2}x^2(x - 3)
$$

**Key Features:**
- **Global minimum**: $x^* \approx -0.1547$, $f(x^*) \approx -0.04$
- **Non-smooth point (kink)**: At $x = 3$ (similar to ReLU activations)
- **Subgradient discontinuity**: Jump from $-4$ to $5$ at the kink

---

## 🎯 Learning Objectives

1. **Non-smooth optimization** — Handling kinks via subgradients
2. **Convergence analysis** — Step size sensitivity and stability
3. **Stochastic methods** — Noise effects and learning rate schedules
4. **Initialization effects** — Basin of attraction and local geometry
5. **Software engineering** — Modular design, documentation, testing

---

## 🚀 Quick Start

### Option 1: Google Colab

Click the "Open in Colab" badge above. The notebook will automatically:
1. Clone the repository
2. Install dependencies
3. Execute all cells

### Option 2: Local Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/gradient-descent-capstone.git
cd gradient-descent-capstone

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Jupyter notebook
jupyter notebook gradient_descent_capstone.ipynb
```

---

## 📁 Project Structure

```
gradient-descent-capstone/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore rules
├── gradient_descent_capstone.ipynb     # Main analysis notebook
│
└── src/                                # Modular source code
    ├── __init__.py                     # Package initialization
    ├── config.py                       # Experiment parameters
    ├── functions.py                    # Mathematical functions (f, g, gradients)
    ├── optimizers.py                   # GD and SGD implementations
    └── visualization.py                # Publication-quality plots
```

**Design Principles:**
- **Modularity**: Clean separation of concerns (config, math, algorithms, visualization)
- **Documentation**: Comprehensive docstrings with mathematical explanations
- **Type Safety**: Full type hints throughout
- **Testing**: Self-test blocks in each module
- **Educational**: Comments connecting to ML theory

---

##  Key Results

### 1. Function Landscape

The objective function exhibits a non-smooth kink at $x=3$, similar to ReLU activations in neural networks:

<p align="center">
  <em>(Landscape visualization will appear here after running the notebook)</em>
</p>

**Observations:**
- Function is smooth everywhere except at the kink
- Global minimum lies in the smooth region
- Subgradient method handles non-smoothness without modification

### 2. Step Size Sensitivity

Analysis of convergence behavior across different learning rates:

**Empirically optimal learning rate**: $\eta \approx 0.29$ achieves convergence in approximately 3 iterations.

| Step Size ($\eta$) | Iterations | Convergence Rate ($\rho$) | Classification |
|-------------------|------------|--------------------------|-------|
| 0.05 | ~80 | 0.827 | Conservative |
| 0.10 | ~35 | 0.654 | Moderate |
| 0.15 | ~18 | 0.480 | Accelerated |
| 0.20 | ~10 | N/A | Near-optimal |
| **0.29** | **~3** | **N/A** | **Empirically optimal** |
| 0.30+ | Diverges | — | Unstable |

**Theoretical bound**: $\eta < 2/L \approx 0.33$ for stability.

### 3. SGD Analysis

Comparison of learning rate schedules:

| Schedule | Convergence | Final Accuracy | Use Case |
|----------|-------------|----------------|----------|
| **Constant** ($\eta=0.12$) | Fast (~10 iters to $10^{-2}$) | $10^{-3}$ (noise floor) | Approximate solutions |
| **Diminishing** ($\eta_k = 0.2/(1+0.02k)$) | Slower | $10^{-9}$ (exact) | Exact convergence required |

**Finding**: Constant learning rates exhibit a noise floor due to gradient variance, while diminishing schedules guarantee exact convergence at the cost of slower initial progress.

---

## 🔬 Technical Highlights

### Gradient Descent Implementation

```python
from src import optimizers

result = optimizers.gradient_descent(
    x0=-1.0,           # Initial point
    eta=0.15,          # Learning rate
    max_iters=200      # Maximum iterations
)

# Access results
print(f"Final x: {result['x'][-1]:.6f}")
print(f"Final f(x): {result['f'][-1]:.6e}")
print(f"Iterations: {len(result['x'])}")
```

**Features:**
- Automatic subgradient handling at non-smooth points
- Divergence detection
- Convergence tolerance checking
- Full trajectory history

### Visualization

```python
from src import visualization

# Generate all analysis figures
visualization.generate_all_figures(output_dir="figures")
```

**Generated plots:**
1. **Landscape**: Function and gradient visualization
2. **Trajectories**: GD paths from different starting points
3. **Step size sensitivity**: 3-panel analysis (convergence, U-curve, stability map)
4. **SGD analysis**: 2-panel comparison (sample paths, schedules)

---

## 📊 ML Connections

| This Project | Neural Network Training | Observation |
|--------------|------------------------|---------|
| Kink at $x=3$ | ReLU non-smoothness | Subgradients applicable without modification |
| Optimal $\eta \approx 0.29$ | Learning rate tuning | Order-of-magnitude improvement possible |
| SGD noise floor | Mini-batch variance | Constant learning rate limits achievable precision |
| Diminishing schedule | LR annealing | Necessary condition for exact convergence |
| Stability map | LR warmup/decay | Initialization-dependent stability regions |
| Convergence rate $\rho$ | Training curves | Linear convergence for strongly convex functions |

---

## 📚 Mathematical Background

### Convergence Theory

For strongly convex $f$ with parameter $\mu$ and $L$-Lipschitz gradient:

$$
|x_{k+1} - x^*| \leq (1 - \eta\mu)|x_k - x^*|
$$

**Key parameters:**
- Strong convexity: $\mu \approx 3.464$ (at $x^*$)
- Lipschitz constant: $L \approx 6.0$ (over operating range)
- Optimal step size: $\eta^* = 2/(\mu + L) \approx 0.21$
- Stability bound: $\eta < 2/L \approx 0.33$

### Subgradient Calculus

At the non-smooth point $x=3$:

$$
\partial f(3) = [-4, 5]
$$

Any value in this interval constitutes a valid subgradient for descent. This implementation employs the midpoint $(−4+5)/2 = 0.5$.

---

## 🧪 Extensions

Potential directions for future work:

1. **Higher dimensions**: Extend to $f: \mathbb{R}^n \to \mathbb{R}$ with non-smooth terms
2. **Momentum methods**: Implement Nesterov acceleration, Adam
3. **Line search**: Backtracking to automatically tune $\eta$
4. **Constrained optimization**: Projected GD for box constraints
5. **Real neural networks**: Apply insights to MNIST/CIFAR-10 training

---

## 🛠️ Development

### Running Tests

```bash
# Test individual modules
python -m src.functions
python -m src.optimizers
python -m src.visualization

# All tests should pass with ✓ marks
```

### Code Quality

The codebase follows best practices:
- **Type hints**: Full type annotations
- **Docstrings**: Google-style with mathematical context
- **Modularity**: Clean separation of concerns
- **Validation**: Input checking and error handling

### Dependencies

Core requirements:
- Python 3.12+
- NumPy 2.0+
- Matplotlib 3.10+
- Pandas 2.0+

See `requirements.txt` for exact versions.

---

## 📖 References

**Optimization Theory:**
- Boyd & Vandenberghe, *Convex Optimization* (2004)
- Nocedal & Wright, *Numerical Optimization* (2006)
- Bubeck, *Convex Optimization: Algorithms and Complexity* (2015)

**Stochastic Methods:**
- Bottou et al., *Optimization Methods for Large-Scale Machine Learning* (2018)
- Ruder, *An overview of gradient descent optimization algorithms* (2016)

**Subgradients:**
- Shor, *Minimization Methods for Non-Differentiable Functions* (1985)

---

## 📝 License

MIT License - see LICENSE file for details.

---

## 🙏 Project Information

This capstone project demonstrates:
- Understanding of optimization theory and convergence analysis
- Implementation of gradient-based algorithms
- Application of software engineering principles
- Technical documentation and communication

**Author**: Shiong Tan
**Contact**: shiongtan@gmail.com
**Date**: November 2025

---

## ❓ Frequently Asked Questions

**Q: Why use 1D optimization rather than higher-dimensional problems?**

A: One-dimensional optimization enables complete visualization and analytical treatment of convergence behavior. The fundamental insights regarding step size sensitivity, stochastic gradient trade-offs, and non-smooth optimization transfer directly to high-dimensional settings encountered in neural network training.

**Q: How does this implementation compare to scipy.optimize?**

A: This implementation prioritizes educational transparency and explicit subgradient handling. For production applications, scipy.optimize.minimize() is recommended. However, scipy's treatment of non-differentiable points is implicit, whereas this implementation explicitly demonstrates subgradient methods.

**Q: Usage and Attribution**

A: This code is released under the MIT License, permitting unrestricted use. Academic work utilizing this repository should include appropriate citation.

**Q: Troubleshooting Colab Execution**

A: Ensure the following:
1. GitHub repository URL is correctly specified in the setup cell
2. Cells are executed sequentially
3. Repository contains requirements.txt with correct dependencies

---