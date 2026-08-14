import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np
from src.simulation.galton_board import GaltonBoardSimulation


def run_live_galton_simulation(
    sim: GaltonBoardSimulation,
    substeps_per_frame: int = 12,
    dt: float = 0.01,
) -> None:
    """Render interactive dual-panel live experiment and real-time statistical overlay."""

    # Set up dark modern theme style
    fig, (ax_board, ax_stats) = plt.subplots(
        1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    fig.patch.set_facecolor("#1e1e2e")
    
    for ax in (ax_board, ax_stats):
        ax.set_facecolor("#181825")
        ax.tick_params(colors="#cdd6f4")
        for spine in ax.spines.values():
            spine.set_color("#45475a")

    # Left Panel: Physical Galton Board
    outer_w = 0.5 * (sim.num_rows + 2) * sim.horizontal_spacing + 6.0
    ax_board.set_xlim(-outer_w, outer_w)
    ax_board.set_ylim(sim.bin_bottom_y - 3.0, sim.funnel_top_y + 5.0)
    ax_board.set_aspect("equal")
    ax_board.set_title("Live Physics Galton Board Simulation", color="#cdd6f4", fontsize=14, pad=12)
    ax_board.set_xlabel("X Position (m)", color="#a6adc8")
    ax_board.set_ylabel("Y Position (m)", color="#a6adc8")
    ax_board.grid(True, linestyle="--", alpha=0.15, color="#89b4fa")

    # Render fixed structural walls
    for wall in sim.walls:
        ax_board.plot(
            [wall.p1.x, wall.p2.x],
            [wall.p1.y, wall.p2.y],
            color="#fab387" if "funnel" in wall.name or "neck" in wall.name else "#89b4fa",
            linewidth=2.5 if "outer" in wall.name or "floor" in wall.name else 1.8,
        )

    # Render fixed pegs
    for peg in sim.pegs:
        peg_circle = patches.Circle(
            (peg.position.x, peg.position.y),
            peg.radius,
            facecolor="#f9e2af",
            edgecolor="#11111b",
            linewidth=1.0,
            alpha=0.9,
        )
        ax_board.add_patch(peg_circle)

    # Container for dynamic marble patches & spin lines
    marble_patches = {}
    spin_lines = {}

    # Right Panel: Real-Time Analytical Overlay
    ax_stats.set_title("Live Statistical Overlay & Chi-Square Goodness-of-Fit", color="#cdd6f4", fontsize=14, pad=12)
    ax_stats.set_xlabel("Bin Center Position", color="#a6adc8")
    ax_stats.set_ylabel("Marble Count", color="#a6adc8")
    ax_stats.grid(True, linestyle="--", alpha=0.15, color="#89b4fa")

    # Initial plot elements for right panel
    bin_centers = np.array(sim.bin_centers)
    bin_width = sim.bin_width
    bar_width = bin_width * 0.85

    bars = ax_stats.bar(
        bin_centers,
        sim.bin_counts,
        width=bar_width,
        color="#a6e3a1",
        edgecolor="#11111b",
        alpha=0.7,
        label="Observed Settled Counts",
    )

    (line_binomial,) = ax_stats.plot(
        [], [], "o--", color="#f38ba8", linewidth=2, markersize=5, label="Theoretical Binomial B(n, 0.5)"
    )
    (line_normal,) = ax_stats.plot(
        [], [], "-", color="#89b4fa", linewidth=2.5, label="Fitted Normal N(μ, σ²)"
    )

    # Real-Time Statistics Text Panel
    stats_text = ax_stats.text(
        0.03,
        0.95,
        "",
        transform=ax_stats.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#313244", edgecolor="#585b70", alpha=0.9),
        color="#cdd6f4",
        fontfamily="monospace",
        fontsize=10,
    )

    ax_stats.legend(loc="upper right", facecolor="#313244", edgecolor="#585b70", labelcolor="#cdd6f4")
    ax_stats.set_xlim(bin_centers[0] - bin_width, bin_centers[-1] + bin_width)
    ax_stats.set_ylim(0, max(10, sim.num_balls * 0.35))

    def update_frame(_frame_idx):
        # Step physics multiple substeps per visual frame for high speed & stability
        for _ in range(substeps_per_frame):
            sim.step_physics(dt)

        # Update left panel: Marbles & Spin Lines
        current_marble_ids = {m.id for m in sim.marbles}

        for m_id in list(marble_patches.keys()):
            if m_id not in current_marble_ids:
                marble_patches[m_id].remove()
                spin_lines[m_id].remove()
                del marble_patches[m_id]
                del spin_lines[m_id]

        for m in sim.marbles:
            color = "#a6e3a1" if m.settled else "#f5e0dc" if m.velocity.length < 1.0 else "#cba6f7"
            if m.id not in marble_patches:
                patch = patches.Circle(
                    (m.position.x, m.position.y),
                    m.radius,
                    facecolor=color,
                    edgecolor="#11111b",
                    linewidth=0.8,
                )
                ax_board.add_patch(patch)
                marble_patches[m.id] = patch

                dx = m.radius * np.cos(m.angle)
                dy = m.radius * np.sin(m.angle)
                (line,) = ax_board.plot(
                    [m.position.x, m.position.x + dx],
                    [m.position.y, m.position.y + dy],
                    color="#11111b",
                    linewidth=1.2,
                )
                spin_lines[m.id] = line
            else:
                patch = marble_patches[m.id]
                patch.set_center((m.position.x, m.position.y))
                patch.set_facecolor(color)

                dx = m.radius * np.cos(m.angle)
                dy = m.radius * np.sin(m.angle)
                spin_lines[m.id].set_data(
                    [m.position.x, m.position.x + dx],
                    [m.position.y, m.position.y + dy],
                )

        # Update right panel: Stats & Distributions
        st = sim.get_statistics()
        counts = sim.bin_counts

        for bar, count in zip(bars, counts):
            bar.set_height(count)

        if st["total_N"] > 0:
            line_binomial.set_data(bin_centers, st["binomial_counts"])
            line_normal.set_data(st["normal_curve_x"], st["normal_curve_y"])
            max_y = max(max(counts), max(st["binomial_counts"]), max(st["normal_curve_y"]))
            ax_stats.set_ylim(0, max(10, max_y * 1.25))

        p_val_str = f"{st['p_value']:.4f}" if st["p_value"] >= 0.0001 else f"{st['p_value']:.2e}"
        panel_content = (
            f"--- LIVE EXPERIMENT STATS ---\n"
            f"Total Settled (N) : {st['total_N']} / {sim.num_balls}\n"
            f"Mean (μ)          : {st['mean']:.3f}\n"
            f"Variance (σ²)     : {st['variance']:.3f}\n"
            f"Std Dev (σ)       : {st['std_dev']:.3f}\n"
            f"Skewness          : {st['skewness']:.3f}\n"
            f"-----------------------------\n"
            f"Chi-Square (χ²)   : {st['chi2_stat']:.3f}\n"
            f"Goodness-of-Fit p : {p_val_str}"
        )
        stats_text.set_text(panel_content)

        return list(marble_patches.values()) + list(spin_lines.values()) + list(bars) + [line_binomial, line_normal, stats_text]

    _anim = animation.FuncAnimation(
        fig,
        update_frame,
        interval=15,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )

    plt.tight_layout()
    plt.show()
