"""Optimization algorithms: Gradient Descent and Stochastic Gradient Descent.

This module implements gradient descent (GD) and stochastic gradient descent (SGD)
with various learning rate schedules.

Functions:
    gradient_descent: Deterministic gradient descent
    sgd: Stochastic gradient descent with noise
    estimate_convergence_rate: Analyze linear convergence rate
"""

import numpy as np
from typing import Optional
from .functions import f, f_prime, subgradient
from .config import CONVERGENCE_TOL, DIVERGENCE_THRESHOLD, X_STAR


def gradient_descent(
    x0: float,
    eta: float,
    max_iters: int = 200,
    tol: float = CONVERGENCE_TOL,
    divergence_threshold: float = DIVERGENCE_THRESHOLD
) -> dict:
    """
    Gradient descent: x_{k+1} = x_k - η∇f(x_k).

    Args:
        x0: Initial point
        eta: Step size (learning rate)
        max_iters: Maximum iterations
        tol: Convergence tolerance (stop if |f(x_k) - f(x_{k-1})| < tol)
        divergence_threshold: Divergence detection threshold

    Returns:
        Dictionary with keys:
            - x: Array of iterate positions
            - f: Array of function values
            - grad: Array of gradient values

    Raises:
        ValueError: If algorithm diverges (f > divergence_threshold) or invalid parameters

    Convergence Theory:
        For strongly convex f with parameter μ and L-Lipschitz gradient:
            - Linear convergence rate: |x_k - x*| ≤ (1 - ημ)^k |x_0 - x*|
            - Stability condition: η < 2/L
            - Optimal step size: η* = 2/(μ + L)

    ML Analogy:
        Batch gradient descent with full dataset gradients.
        Used when exact gradients are available (small datasets or deterministic problems).
    """
    # Input validation
    if eta <= 0:
        raise ValueError(f"Step size must be positive, got eta={eta}")
    if max_iters <= 0:
        raise ValueError(f"max_iters must be positive, got {max_iters}")
    if not np.isfinite(x0):
        raise ValueError(f"Initial point must be finite, got x0={x0}")
    if tol < 0:
        raise ValueError(f"Tolerance must be non-negative, got tol={tol}")

    x_history = [x0]
    f_history = [f(x0)]
    grad_history = [f_prime(x0)]

    for k in range(max_iters):
        x_current = x_history[-1]
        grad_current = subgradient(x_current)
        x_next = x_current - eta * grad_current
        f_next = f(x_next)

        x_history.append(x_next)
        f_history.append(f_next)
        grad_history.append(f_prime(x_next))

        # Divergence check
        if f_next > divergence_threshold:
            raise ValueError(
                f"Divergence detected at iteration {k}: f={f_next:.2e}. "
                f"Try reducing step size (current η={eta})."
            )

        # Convergence check
        if abs(f_next - f_history[-2]) < tol:
            break

    return {
        "x": np.array(x_history),
        "f": np.array(f_history),
        "grad": np.array(grad_history),
    }


def sgd(
    x0: float,
    schedule: str,
    eta: Optional[float] = None,
    eta0: Optional[float] = None,
    gamma: Optional[float] = None,
    noise_std: float = 0.5,
    max_iters: int = 200,
    seed: int = 42,
    tol: float = CONVERGENCE_TOL,
    divergence_threshold: float = DIVERGENCE_THRESHOLD
) -> dict:
    """
    Stochastic gradient descent with noisy gradients.

    Simulates mini-batch gradient noise: ∇f̃(x) = ∇f(x) + N(0, σ²)

    Args:
        x0: Initial point
        schedule: Learning rate schedule ('constant' or 'diminishing')
        eta: Step size for constant schedule
        eta0: Initial step size for diminishing schedule
        gamma: Decay rate for diminishing schedule (η_k = η0/(1 + γk))
        noise_std: Standard deviation of gradient noise (simulates mini-batch variance)
        max_iters: Maximum iterations
        seed: Random seed for reproducibility
        tol: Convergence tolerance (only used for constant schedule)
        divergence_threshold: Divergence detection threshold

    Returns:
        Dictionary with keys:
            - x: Array of iterate positions
            - f: Array of function values
            - grad: Array of gradient values
            - schedule: Learning rate schedule used

    Raises:
        ValueError: If invalid schedule or divergence detected

    Learning Rate Schedules:
        1. Constant: η_k = η
            - Fast convergence to neighborhood of optimum
            - Does not converge exactly (noise floor)
            - Noise floor ≈ √(ησ²/(2μ))

        2. Diminishing: η_k = η0 / (1 + γk)
            - Guaranteed convergence to optimum (η_k → 0)
            - Slower than constant schedule
            - Required for exact convergence in stochastic setting

    ML Analogy:
        Mini-batch SGD with batch_size << dataset_size.
        Noise represents variance from sampling different mini-batches.

    Theory:
        - Constant schedule: E[f(x_k)] - f(x*) → O(ησ²) as k → ∞
        - Diminishing schedule: E[f(x_k)] - f(x*) → 0 as k → ∞
        - Modern practice: Constant schedule + late-stage annealing
    """
    # Input validation
    if not np.isfinite(x0):
        raise ValueError(f"Initial point must be finite, got x0={x0}")
    if max_iters <= 0:
        raise ValueError(f"max_iters must be positive, got {max_iters}")
    if noise_std < 0:
        raise ValueError(f"noise_std must be non-negative, got {noise_std}")
    if tol < 0:
        raise ValueError(f"Tolerance must be non-negative, got tol={tol}")

    # Validate schedule parameters
    if schedule == "constant":
        if eta is None:
            raise ValueError("Constant schedule requires 'eta' parameter")
        if eta <= 0:
            raise ValueError(f"Step size must be positive, got eta={eta}")
    elif schedule == "diminishing":
        if eta0 is None or gamma is None:
            raise ValueError("Diminishing schedule requires 'eta0' and 'gamma' parameters")
        if eta0 <= 0:
            raise ValueError(f"Initial step size must be positive, got eta0={eta0}")
        if gamma < 0:
            raise ValueError(f"Decay rate must be non-negative, got gamma={gamma}")
    else:
        raise ValueError(f"Unknown schedule: {schedule}. Use 'constant' or 'diminishing'.")

    rng = np.random.default_rng(seed)

    x_history = [x0]
    f_history = [f(x0)]
    grad_history = [f_prime(x0)]

    for k in range(max_iters):
        x_current = x_history[-1]

        # Compute step size based on schedule
        if schedule == "constant":
            eta_k = eta
        elif schedule == "diminishing":
            eta_k = eta0 / (1 + gamma * k)

        # Compute noisy gradient
        grad_true = subgradient(x_current)
        noise = rng.normal(0.0, noise_std)
        grad_noisy = grad_true + noise

        # Update step
        x_next = x_current - eta_k * grad_noisy
        f_next = f(x_next)

        x_history.append(x_next)
        f_history.append(f_next)
        grad_history.append(f_prime(x_next))

        # Divergence check
        if f_next > divergence_threshold:
            raise ValueError(
                f"Divergence at iteration {k}: f={f_next:.2e}. "
                f"Try reducing learning rate."
            )

        # Convergence check (only for constant schedule)
        if schedule == "constant" and abs(f_next - f_history[-2]) < tol:
            break

    return {
        "x": np.array(x_history),
        "f": np.array(f_history),
        "grad": np.array(grad_history),
        "schedule": schedule,
    }


def estimate_convergence_rate(
    history: dict,
    x_star: float = X_STAR,
    skip_transient: int = 10,
    precision_floor: float = 1e-14
) -> tuple[Optional[float], Optional[float], float]:
    """
    Estimate linear convergence rate ρ via log-linear regression.

    For strongly convex functions, gradient descent exhibits linear convergence:
        |x_k - x*| ≈ ρ^k |x_0 - x*|

    Taking logarithms:
        log|x_k - x*| ≈ k·log(ρ) + log|x_0 - x*|

    This function fits a line to log-scale errors to estimate log(ρ).

    Args:
        history: Output from gradient_descent() or sgd()
        x_star: Global minimum
        skip_transient: Skip first N iterations (initial transient phase)
        precision_floor: Minimum gap to avoid log(0)

    Returns:
        Tuple of (empirical_rho, log_rho_slope, r_squared):
            - empirical_rho: ρ = exp(slope) (convergence rate per iteration)
            - log_rho_slope: Slope of log|x_k - x*| vs k
            - r_squared: Goodness of fit (1.0 = perfect linear convergence)

        Returns (None, None, 0.0) if insufficient valid data points.

    Theory:
        For strongly convex f with μ-strong convexity and step size η:
            - Theoretical rate: ρ = 1 - ημ
            - Smaller ρ → faster convergence
            - ρ < 1 required for convergence

    Example:
        >>> hist = gradient_descent(-1.0, 0.15, 100)
        >>> rho, slope, r2 = estimate_convergence_rate(hist)
        >>> print(f"Convergence rate: {rho:.4f}, R² = {r2:.4f}")
        Convergence rate: 0.4804, R² = 1.0000
    """
    gaps = np.abs(history["x"] - x_star)
    gaps = gaps[skip_transient:]

    # Filter out values below precision floor (numerical noise)
    valid = gaps > precision_floor
    if np.sum(valid) < 10:
        # Insufficient data for reliable regression
        return None, None, 0.0

    gaps_valid = gaps[valid]
    k_valid = np.arange(skip_transient, skip_transient + len(gaps))[valid]

    # Log-linear regression: log(gap) = slope * k + intercept
    log_gaps = np.log(gaps_valid)
    coeffs = np.polyfit(k_valid, log_gaps, 1)
    slope = coeffs[0]  # This is log(ρ)
    empirical_rho = np.exp(slope)

    # Compute R² goodness of fit
    predictions = np.polyval(coeffs, k_valid)
    ss_res = np.sum((log_gaps - predictions) ** 2)
    ss_tot = np.sum((log_gaps - np.mean(log_gaps)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return empirical_rho, slope, r_squared


# Self-test
if __name__ == "__main__":
    print("Testing optimizers...")

    # Test GD
    result_gd = gradient_descent(-1.0, 0.15, max_iters=50)
    print(f"✓ GD: x₀=-1.0, η=0.15 → {len(result_gd['x'])} iterations")
    print(f"  Final: x={result_gd['x'][-1]:.6f}, f={result_gd['f'][-1]:.6e}")

    # Test SGD constant
    result_sgd_const = sgd(-1.0, schedule="constant", eta=0.12, max_iters=50, seed=42)
    print(f"✓ SGD constant: {len(result_sgd_const['x'])} iters")

    # Test SGD diminishing
    result_sgd_dim = sgd(-1.0, schedule="diminishing", eta0=0.2, gamma=0.02, max_iters=50, seed=43)
    print(f"✓ SGD diminishing: {len(result_sgd_dim['x'])} iters")

    # Test convergence rate estimation
    rho, slope, r2 = estimate_convergence_rate(result_gd)
    if rho is not None:
        print(f"✓ Convergence rate: ρ={rho:.4f}, R²={r2:.4f}")

    print("✓ All optimizer tests passed")
