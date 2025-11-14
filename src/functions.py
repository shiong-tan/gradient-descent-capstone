"""Mathematical function definitions for gradient descent optimization.

This module implements the objective function f(x) = |g(x)| + 0.5x and its
gradient, including proper handling of the non-smooth point (kink) at x=3.

Functions:
    g: Cubic core function g(x) = 0.5x²(x - 3)
    f: Objective function with kink at x=3
    f_prime: Gradient of f (scalar input)
    f_prime_vectorized: Gradient of f (array input)
    subgradient: Subgradient at kink point x=3
    validate_gradient: Finite-difference validation
    compute_lipschitz_constants: Compute strong convexity and Lipschitz constants
"""

import numpy as np
def g(x: float) -> float:
    """
    Cubic core function: g(x) = 0.5x²(x - 3).

    Args:
        x: Input value

    Returns:
        g(x) = 0.5 * x² * (x - 3)

    Properties:
        - Roots at x=0 and x=3
        - Negative on (0, 3)
        - Used to construct f(x) via absolute value transformation
    """
    return 0.5 * x**2 * (x - 3)


def f(x: float) -> float:
    """
    Objective function: f(x) = |g(x)| + 0.5x.

    Args:
        x: Input value

    Returns:
        f(x) = |g(x)| + 0.5x

    Properties:
        - Non-smooth at x=3 (kink from absolute value)
        - Global minimum at x* ≈ -0.1547
        - f(x*) ≈ -0.0396

    ML Connection:
        Similar non-smoothness appears in neural networks with ReLU activations
    """
    return np.abs(g(x)) + 0.5 * x


def f_vectorized(x: np.ndarray) -> np.ndarray:
    """
    Vectorized objective function for array inputs.

    Args:
        x: NumPy array of input values

    Returns:
        Array of f(x) values

    Note:
        More efficient than applying f() element-by-element for large arrays.
        Uses vectorized operations throughout.
    """
    return np.abs(0.5 * x**2 * (x - 3)) + 0.5 * x


def f_prime(x: float) -> float:
    """
    Gradient of f(x) for x ≠ 3.

    Args:
        x: Input value

    Returns:
        Gradient f'(x):
            - For x < 3: f'(x) = -(3/2)x² + 3x + 1/2
            - For x > 3: f'(x) = (3/2)x² - 3x + 1/2
            - At x = 3: Use subgradient from [-4, 5]

    Note:
        This function is not continuous at x=3. For the kink point,
        use the subgradient() function instead.

    Mathematical Derivation:
        f(x) = |g(x)| + 0.5x
        f'(x) = sign(g(x)) * g'(x) + 0.5
        g'(x) = 1.5x² - 3x

        For x < 3: g(x) < 0, so sign(g(x)) = -1
        For x > 3: g(x) > 0, so sign(g(x)) = +1
    """
    if x < 3:
        return -(3 / 2) * x**2 + 3 * x + 0.5
    else:
        return (3 / 2) * x**2 - 3 * x + 0.5


def f_prime_vectorized(x: np.ndarray) -> np.ndarray:
    """
    Vectorized gradient for array inputs.

    Args:
        x: NumPy array of input values

    Returns:
        Array of gradient values, handling kink at x=3 element-wise

    Note:
        More efficient than applying f_prime() element-by-element
        for large arrays.
    """
    result = np.where(
        x < 3,
        -(3 / 2) * x**2 + 3 * x + 0.5,
        (3 / 2) * x**2 - 3 * x + 0.5,
    )
    return result


def subgradient(x: float, method: str = "midpoint") -> float:
    """
    Subgradient of f at x=3 (kink point).

    Args:
        x: Input value
        method: Method for selecting subgradient at x=3
            - "midpoint": Average of left and right limits (default)
            - "left": Left-sided limit (-4.0)
            - "right": Right-sided limit (5.0)

    Returns:
        Subgradient value:
            - At x≠3: returns f'(x)
            - At x=3: returns value from subdifferential ∂f(3) = [-4, 5]

    Subgradient Theory:
        At non-smooth points, the gradient set (subdifferential) is an interval.
        Any value in this interval is a valid subgradient for descent algorithms.

        At x=3:
            - Left limit: lim_{x→3⁻} f'(x) = -4
            - Right limit: lim_{x→3⁺} f'(x) = 5
            - Subdifferential: ∂f(3) = [-4, 5]

        Common choices:
            - Midpoint: (left + right)/2 = 0.5 (symmetric, used here)
            - Left/Right limit: Can be useful for directional analysis
            - Zero: Valid since 0 ∈ [-4, 5], but may slow convergence
    """
    if abs(x - 3.0) < 1e-9:  # At kink point
        left_limit = -4.0
        right_limit = 5.0

        if method == "midpoint":
            return (left_limit + right_limit) / 2
        elif method == "left":
            return left_limit
        elif method == "right":
            return right_limit
        else:
            raise ValueError(f"Unknown method: {method}. Use 'midpoint', 'left', or 'right'.")

    return f_prime(x)


def validate_gradient(
    test_points: list[float] | None = None,
    h: float = 1e-6,
    tolerance: float = 1e-4
) -> tuple[bool, float]:
    """
    Validate gradient implementation using finite differences.

    Args:
        test_points: List of points to test (default: [-2, -1, 0, 0.5, 1, 1.5, 2, 2.5])
        h: Finite difference step size
        tolerance: Maximum acceptable error

    Returns:
        Tuple of (passed: bool, max_error: float)

    Raises:
        AssertionError: If validation fails

    Finite Difference Formula:
        f'(x) ≈ [f(x+h) - f(x-h)] / (2h)

    Note:
        Avoids x=3 since gradient is discontinuous there.
    """
    if test_points is None:
        test_points = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

    def fd_gradient(x: float) -> float:
        """Finite-difference approximation of gradient."""
        return (f(x + h) - f(x - h)) / (2 * h)

    errors = [abs(f_prime(x) - fd_gradient(x)) for x in test_points]
    max_error = max(errors)
    passed = all(e < tolerance for e in errors)

    if not passed:
        raise AssertionError(
            f"Gradient validation failed: max error {max_error:.2e} > tolerance {tolerance:.2e}"
        )

    return passed, max_error


def compute_lipschitz_constants(
    x_range: tuple[float, float] = (-1, 2.5),
    n_points: int = 1000
) -> dict[str, float]:
    """
    Compute strong convexity parameter μ and Lipschitz constant L.

    Args:
        x_range: Range (x_min, x_max) for computing constants
        n_points: Number of grid points

    Returns:
        Dictionary with keys:
            - mu: Strong convexity parameter at x*
            - L: Lipschitz constant of gradient (max over range)
            - stability_bound: Upper bound on step size (2/L)
            - optimal_step_size: Theoretical optimal step size (2/(μ+L))

    Theory:
        For strongly convex f with parameter μ and L-Lipschitz gradient:
            - Convergence rate: (1 - μ/L)^k
            - Stability: Requires step size η < 2/L
            - Optimal step size: η* = 2/(μ + L)

    Note:
        Near x*, the function is strongly convex with μ ≈ 3.464
    """
    from .config import X_STAR

    # Strong convexity parameter: μ = f''(x*) = -3x* + 3
    mu_exact = -3 * X_STAR + 3

    # Lipschitz constant: L ≈ max |f''(x)| over operating range
    x_grid = np.linspace(x_range[0], x_range[1], n_points)
    # f''(x) = -3x + 3 for x < 3, so max occurs at boundary
    L_operating = np.max(np.abs(-3 * x_grid + 3))

    return {
        "mu": mu_exact,
        "L": L_operating,
        "stability_bound": 2 / L_operating,
        "optimal_step_size": 2 / (mu_exact + L_operating),
    }


# Self-test when module is imported
if __name__ == "__main__":
    try:
        # Try relative import (when run as module)
        from .config import X_STAR, F_STAR
    except ImportError:
        # Fall back to absolute import (when run as script)
        from config import X_STAR, F_STAR

    # Test function values
    assert abs(f(X_STAR) - F_STAR) < 1e-6, "f(x*) mismatch"
    assert abs(f_prime(X_STAR)) < 1e-2, "f'(x*) should be ≈ 0"

    # Validate gradient
    passed, max_error = validate_gradient()
    print(f"✓ Gradient validated: max error {max_error:.2e}")

    # Compute constants
    constants = compute_lipschitz_constants()
    print(f"✓ Strong convexity μ = {constants['mu']:.4f}")
    print(f"✓ Lipschitz constant L ≈ {constants['L']:.4f}")
    print(f"✓ Stability bound: η < {constants['stability_bound']:.4f}")

    print("✓ All function tests passed")
