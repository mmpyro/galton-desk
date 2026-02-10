import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation

from src.simulation.galton_board import SimulationResult


def animate_galton(result: SimulationResult, ball_radius: float) -> None:
    """Render a matplotlib animation from a completed simulation result."""

    positions_x = result.positions_x
    positions_y = result.positions_y
    times = result.times
    spheres = result.spheres

    # Set up the figure and axis
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.set_xlim(-50, 50)
    ax.set_ylim(-10, 120)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title("Galton Board Simulation")
    ax.axhline(y=0, color="brown", linestyle="-", linewidth=2, label="Ground")
    ax.grid(True, alpha=0.3)

    # Add all pegs (spheres) to the plot
    for i, sphere in enumerate(spheres):
        sphere_circle = patches.Circle(
            (sphere.position.x, sphere.position.y),
            sphere.radius,
            color="lightgray",
            edgecolor="darkgray",
            linewidth=1,
            alpha=0.8,
            label="Pegs" if i == 0 else None,
        )
        ax.add_patch(sphere_circle)

    # Create the ball as a circle patch and trajectory line
    ball = patches.Circle(
        (positions_x[0], positions_y[0]),
        ball_radius,
        color="blue",
        label="Object",
    )
    ax.add_patch(ball)
    (trail,) = ax.plot([], [], "-", color="lightblue", linewidth=2, alpha=0.7)
    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=12)
    height_text = ax.text(0.02, 0.90, "", transform=ax.transAxes, fontsize=12)
    ax.legend(loc="upper right")

    def init():
        """Initialize the animation."""
        ball.set_center((positions_x[0], positions_y[0]))
        trail.set_data([], [])
        time_text.set_text("")
        height_text.set_text("")
        return ball, trail, time_text, height_text

    def animate_frame(frame):
        """Update the animation for each frame."""
        ball.set_center((positions_x[frame], positions_y[frame]))
        trail.set_data(positions_x[: frame + 1], positions_y[: frame + 1])
        time_text.set_text(f"Time: {times[frame]:.2f} s")
        height_text.set_text(f"Height: {max(0, positions_y[frame]):.2f} m")
        return ball, trail, time_text, height_text

    # Create and show the animation
    _anim = animation.FuncAnimation(  # noqa: F841 — must keep a reference
        fig,
        animate_frame,
        init_func=init,
        frames=len(positions_x),
        interval=50,
        blit=True,
        repeat=True,
    )

    plt.tight_layout()
    plt.show()
