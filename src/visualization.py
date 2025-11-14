"""Visualization functions for gradient descent analysis.

This module provides publication-quality plotting functions for analyzing
gradient descent and SGD behavior.

Functions:
    plot_landscape: Function and gradient visualization
    plot_trajectories: GD paths overlaid on landscape
    plot_step_size_sensitivity: Three-panel step size analysis
    plot_sgd_analysis: Two-panel SGD convergence analysis
    setup_plotting_style: Configure matplotlib defaults
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple

from .functions import f, f_vectorized, f_prime_vectorized
from .optimizers import gradient_descent, sgd
from .config import (
    X_STAR,
    F_STAR,
    KINK_LOCATION,
    INITIAL_POINTS,
    GD_STEP_SIZES,
    MAX_ITERATIONS,
    SGD_CONSTANT_ETA,
    SGD_DIMINISHING_ETA0,
    SGD_DIMINISHING_GAMMA,
    NOISE_STD,
    PLOT_STYLE,
    FIGURE_DPI,
    SAVEFIG_DPI,
)


def setup_plotting_style():
    """Configure matplotlib plotting style and defaults."""
    plt.style.use(PLOT_STYLE)
    plt.rcParams["figure.dpi"] = FIGURE_DPI
    plt.rcParams["savefig.dpi"] = SAVEFIG_DPI


def plot_landscape(save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot f(x) and f'(x) to visualize the optimization landscape.

    Args:
        save_path: Optional path to save figure

    Returns:
        matplotlib Figure object

    Visualization:
        - Left panel: Function f(x) with global minimum and kink marked
        - Right panel: Gradient f'(x) showing subgradient discontinuity

    Key Features:
        - Global minimum x* marked with vertical line
        - Kink at x=3 marked in red
        - Zero gradient line for reference
    """
    x = np.linspace(-1, 5, 600)
    y_f = f_vectorized(x)
    y_fp = f_prime_vectorized(x)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Panel 1: f(x)
    ax1.plot(x, y_f, "b-", linewidth=2, label="$f(x)$")
    ax1.axvline(X_STAR, color="green", linestyle="--", label=f"$x^* = {X_STAR:.3f}$")
    ax1.axvline(KINK_LOCATION, color="red", linestyle="--", alpha=0.5, label="kink ($x=3$)")
    ax1.set_xlabel("$x$", fontsize=12)
    ax1.set_ylabel("$f(x)$", fontsize=12)
    ax1.set_title("Function Landscape", fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel 2: f'(x)
    ax2.plot(x, y_fp, "purple", linewidth=2, label="$f'(x)$")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.axvline(X_STAR, color="green", linestyle="--", label="$x^*$")
    ax2.axvline(KINK_LOCATION, color="red", linestyle="--", alpha=0.5, label="kink")
    ax2.set_xlabel("$x$", fontsize=12)
    ax2.set_ylabel("$f'(x)$", fontsize=12)
    ax2.set_title("Gradient (subgradient discontinuity at $x=3$)", fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_trajectories(
    eta: float = 0.15,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot GD trajectories overlaid on function landscape.

    Args:
        eta: Step size to use for all trajectories
        save_path: Optional path to save figure

    Returns:
        matplotlib Figure object

    Visualization:
        Shows how gradient descent converges from different starting points,
        with each trajectory plotted as (x, f(x)) path through the landscape.

    Key Features:
        - Function landscape shown in gray background
        - Each starting point gets a different color
        - Global minimum marked with red star
        - Trajectories show descent paths
    """
    x_plot = np.linspace(-1.2, 3.2, 500)
    y_plot = f_vectorized(x_plot)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot function landscape in background
    ax.plot(
        x_plot,
        y_plot,
        color="gray",
        linewidth=2.5,
        alpha=0.3,
        label="$f(x)$",
        zorder=1,
    )

    # Plot trajectories for each starting point
    colors = ["C0", "C1", "C2"]

    for x0, color in zip(INITIAL_POINTS, colors):
        hist = gradient_descent(x0, eta, max_iters=MAX_ITERATIONS)
        # Plot trajectory as (x, f(x)) to show path through landscape
        ax.plot(
            hist["x"],
            hist["f"],
            marker="o",
            color=color,
            markersize=4,
            alpha=0.8,
            linewidth=2,
            label=f"$x_0 = {x0}$",
            zorder=2,
        )

    # Mark global minimum with star
    ax.scatter(
        [X_STAR],
        [F_STAR],
        color="red",
        s=200,
        marker="*",
        edgecolor="black",
        linewidth=1.5,
        zorder=10,
        label=f"$x^* = {X_STAR:.3f}$",
    )

    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel("$f(x)$", fontsize=12)
    ax.set_title(f"Gradient Descent Trajectories ($\\eta = {eta}$)", fontsize=13)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_step_size_sensitivity(save_path: Optional[Path] = None) -> plt.Figure:
    """
    Three-panel step size analysis: convergence, U-curve, stability map.

    Args:
        save_path: Optional path to save figure

    Returns:
        matplotlib Figure object

    Panels:
        A. Convergence Dynamics: Log-scale convergence for different step sizes
        B. U-Curve Trade-off: Iterations vs step size (optimal point marked)
        C. Stability Map: Heatmap of convergence over (x0, η) grid

    Key Insights:
        - Panel A: Linear convergence (straight lines on log scale)
        - Panel B: Optimal step size minimizes iterations
        - Panel C: Stability boundary at η ≈ 0.30
    """
    fig = plt.figure(figsize=(15, 5))

    # Panel A: Convergence dynamics
    ax1 = plt.subplot(1, 3, 1)
    for eta in GD_STEP_SIZES:
        hist = gradient_descent(-1.0, eta, MAX_ITERATIONS)
        gaps = np.maximum(hist["f"] - F_STAR, 1e-16)
        ax1.semilogy(gaps, label=f"$\\eta={eta:.2f}$", linewidth=2)
    ax1.axhline(1e-8, color="gray", linestyle="--", label="tol=$10^{-8}$")
    ax1.set_xlabel("Iteration $k$", fontsize=11)
    ax1.set_ylabel("$f(x_k) - f(x^*)$", fontsize=11)
    ax1.set_title("(A) Convergence Dynamics", fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel B: U-curve (iterations vs step size)
    ax2 = plt.subplot(1, 3, 2)
    eta_grid = np.linspace(0.02, 0.40, 50)
    iterations_grid = []

    for eta in eta_grid:
        try:
            hist = gradient_descent(-1.0, eta, MAX_ITERATIONS)
            gaps = hist["f"] - F_STAR
            if np.any(np.isnan(gaps)) or np.any(np.isinf(gaps)) or np.any(gaps > 1e10):
                iterations_grid.append(np.inf)
            else:
                k_converged = np.where(gaps < 1e-8)[0]
                iterations_grid.append(
                    k_converged[0] if len(k_converged) > 0 else MAX_ITERATIONS
                )
        except (ValueError, RuntimeError, OverflowError):
            iterations_grid.append(np.inf)

    iterations_grid = np.array(iterations_grid)
    valid_mask = iterations_grid < MAX_ITERATIONS

    ax2.plot(
        eta_grid[valid_mask],
        iterations_grid[valid_mask],
        "o-",
        color="purple",
        linewidth=2,
    )

    if np.any(valid_mask):
        opt_idx = np.argmin(iterations_grid[valid_mask])
        opt_eta = eta_grid[valid_mask][opt_idx]
        opt_iters = iterations_grid[valid_mask][opt_idx]
        ax2.axvline(
            opt_eta,
            color="green",
            linestyle="--",
            label=f"optimal $\\eta \\approx {opt_eta:.2f}$",
        )
        ax2.plot(opt_eta, opt_iters, "g*", markersize=15)

    ax2.set_xlabel("Step size $\\eta$", fontsize=11)
    ax2.set_ylabel("Iterations to convergence", fontsize=11)
    ax2.set_title("(B) U-Curve Trade-off", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Panel C: Stability map
    ax3 = plt.subplot(1, 3, 3)
    x0_grid = np.linspace(-1, 3, 30)
    eta_grid_2d = np.linspace(0.02, 0.40, 30)
    stability_map = np.zeros((len(eta_grid_2d), len(x0_grid)))

    for i, eta in enumerate(eta_grid_2d):
        for j, x0 in enumerate(x0_grid):
            try:
                hist = gradient_descent(x0, eta, max_iters=50)
                gaps = hist["f"] - F_STAR
                if np.any(np.isnan(gaps)) or np.any(gaps > 1e10):
                    stability_map[i, j] = 50
                else:
                    k_conv = np.where(gaps < 1e-8)[0]
                    stability_map[i, j] = k_conv[0] if len(k_conv) > 0 else 50
            except (ValueError, RuntimeError, OverflowError):
                stability_map[i, j] = 50

    im = ax3.imshow(
        stability_map,
        aspect="auto",
        origin="lower",
        extent=[x0_grid[0], x0_grid[-1], eta_grid_2d[0], eta_grid_2d[-1]],
        cmap="viridis_r",
    )
    ax3.axhline(0.30, color="red", linestyle="--", linewidth=1.5, label="$\\eta=0.30$ (instability)")
    ax3.axvline(3.0, color="red", linestyle="--", alpha=0.7, label="kink ($x=3$)")
    ax3.set_xlabel("Initial position $x_0$", fontsize=11)
    ax3.set_ylabel("Step size $\\eta$", fontsize=11)
    ax3.set_title("(C) Stability Map", fontsize=12)
    ax3.legend(loc="upper left", fontsize=8)
    plt.colorbar(im, ax=ax3, label="Iterations to convergence")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_sgd_analysis(save_path: Optional[Path] = None) -> plt.Figure:
    """
    Two-panel SGD analysis: stochasticity and convergence.

    Args:
        save_path: Optional path to save figure

    Returns:
        matplotlib Figure object

    Panels:
        A. Sample Paths: Multiple SGD runs from same starting point
        B. Convergence Comparison: Constant vs diminishing schedules

    Key Insights:
        - Panel A: Shows trajectory variance from gradient noise
        - Panel B: Constant schedule has noise floor, diminishing converges exactly
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: Sample Paths (intuitive view of stochasticity)
    x0 = 2.2
    eta = SGD_CONSTANT_ETA
    colors = ["C0", "C1", "C2"]

    for i, color in enumerate(colors):
        history = sgd(
            x0,
            schedule="constant",
            eta=eta,
            max_iters=100,
            noise_std=NOISE_STD,
            seed=42 + i,
        )
        iterations = np.arange(len(history["x"]))
        ax1.plot(
            iterations,
            history["x"],
            color=color,
            linewidth=1.5,
            alpha=0.7,
            label=f"run {i+1}",
        )

    ax1.axhline(
        y=X_STAR,
        color="C3",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label=f"$x^* = {X_STAR:.4f}$",
    )
    ax1.set_xlabel("iteration $k$", fontsize=11)
    ax1.set_ylabel("$x_k$", fontsize=11)
    ax1.set_title(f"(A) Sample Paths ($\\eta={eta}$, $\\sigma={NOISE_STD}$)", fontsize=12)
    ax1.legend(loc="best", framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Panel B: Convergence Comparison (quantitative analysis)
    # Constant schedule
    hist_const = sgd(
        -1.0,
        schedule="constant",
        eta=SGD_CONSTANT_ETA,
        noise_std=NOISE_STD,
        max_iters=MAX_ITERATIONS,
        seed=42,
    )
    gaps_const = np.maximum(hist_const["f"] - F_STAR, 1e-16)
    ax2.semilogy(
        gaps_const,
        label=f"Constant $\\eta={SGD_CONSTANT_ETA}$",
        color="orange",
        linewidth=2,
        alpha=0.7,
    )

    # Diminishing schedule
    hist_dim = sgd(
        -1.0,
        schedule="diminishing",
        eta0=SGD_DIMINISHING_ETA0,
        gamma=SGD_DIMINISHING_GAMMA,
        noise_std=NOISE_STD,
        max_iters=MAX_ITERATIONS,
        seed=43,
    )
    gaps_dim = np.maximum(hist_dim["f"] - F_STAR, 1e-16)
    ax2.semilogy(
        gaps_dim,
        label=f"Diminishing $\\eta_0={SGD_DIMINISHING_ETA0}$, $\\gamma={SGD_DIMINISHING_GAMMA}$",
        color="blue",
        linewidth=2,
        alpha=0.7,
    )

    # Reference lines
    ax2.axhline(1e-8, color="gray", linestyle="--", label="high precision")
    ax2.axhline(1e-3, color="gray", linestyle=":", label="practical tolerance")

    ax2.set_xlabel("Iteration $k$", fontsize=11)
    ax2.set_ylabel("$f(x_k) - f(x^*)$", fontsize=11)
    ax2.set_title("(B) Convergence: Constant vs Diminishing", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def generate_all_figures(output_dir: Path) -> dict[str, plt.Figure]:
    """
    Generate all analysis figures and save them.

    Args:
        output_dir: Directory to save figures (will be created if doesn't exist)

    Returns:
        Dictionary mapping figure names to Figure objects

    Figures Generated:
        - landscape.png: Function and gradient visualization
        - trajectories.png: GD paths from different starting points
        - step_size_sensitivity.png: Three-panel step size analysis
        - sgd_analysis.png: Two-panel SGD comparison

    Example:
        >>> from pathlib import Path
        >>> figures = generate_all_figures(Path("figures"))
        >>> plt.show()  # Display all figures
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    setup_plotting_style()

    figures = {
        "landscape": plot_landscape(save_path=output_dir / "landscape.png"),
        "trajectories": plot_trajectories(save_path=output_dir / "trajectories.png"),
        "step_size_sensitivity": plot_step_size_sensitivity(
            save_path=output_dir / "step_size_sensitivity.png"
        ),
        "sgd_analysis": plot_sgd_analysis(save_path=output_dir / "sgd_analysis.png"),
    }

    print(f"✓ All figures saved to: {output_dir.absolute()}")
    return figures


# Self-test
if __name__ == "__main__":
    print("Testing visualizations...")
    setup_plotting_style()

    # Test each plot function
    fig1 = plot_landscape()
    print("✓ Landscape plot generated")

    fig2 = plot_trajectories()
    print("✓ Trajectories plot generated")

    fig3 = plot_step_size_sensitivity()
    print("✓ Step size sensitivity plot generated")

    fig4 = plot_sgd_analysis()
    print("✓ SGD analysis plot generated")

    print("✓ All visualization tests passed")
    plt.show()
