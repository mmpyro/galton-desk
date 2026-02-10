import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from src.physics.vector import Vector
from src.physics.calculus import rk4
from src.simulation.calculus import colision
from src.simulation.point import Point
from src.simulation.sphere import Sphere


if __name__ == "__main__":
    # Simulation parameters
    dt = 0.05  # Smaller timestep for smoother animation
    g = -9.81

    # Define acceleration function (gravity is constant, but this pattern
    # allows for state-dependent forces like springs or drag)
    def acceleration(state: Vector) -> Vector:
        return Vector(0, g, 0)

    # Initial conditions
    point = Point(0.001, 0.5, Vector(0.1, 100, 0), Vector(0, 0, 0), Vector(0, g, 0))
    
    # Create Galton board triangle arrangement of spheres
    # Parameters for the triangle
    num_rows = 7
    peg_radius = 2
    horizontal_spacing = 8  # Horizontal distance between peg centers
    vertical_spacing = 10   # Vertical distance between rows
    top_y = 80              # Y position of the first row
    absorption = 0.4        # Energy absorption on collision
    
    spheres = []
    for row in range(num_rows):
        # Number of pegs in this row
        num_pegs = row + 1
        # Calculate the starting x position to center the row
        row_width = (num_pegs - 1) * horizontal_spacing
        start_x = -row_width / 2
        # Y position for this row
        y = top_y - row * vertical_spacing
        
        for peg in range(num_pegs):
            x = start_x + peg * horizontal_spacing
            sphere = Sphere(peg_radius, Vector(x, y, 0), absorption)
            spheres.append(sphere)
    
    t = 0

    # Pre-compute the simulation trajectory
    positions_x = [point.position.x]
    positions_y = [point.position.y]
    times = [t]

    # Simulate until object hits the ground (y <= 0)
    while point.position.y > 0:
        dv = rk4(acceleration, point.velocity, dt)
        point.velocity = point.velocity + dv
        dr = point.velocity * dt
        point.position = point.position + dr
        # Check collision with all spheres
        for sphere in spheres:
            if sphere.is_colliding(point):
                colision(point, sphere)
        t += dt
        positions_x.append(point.position.x)
        positions_y.append(point.position.y)
        times.append(t)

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
            label="Pegs" if i == 0 else None  # Only label the first one
        )
        ax.add_patch(sphere_circle)

    # Create the ball as a circle patch and trajectory line
    ball = patches.Circle(
        (positions_x[0], positions_y[0]),
        point.radius,
        color="blue",
        label="Object"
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

    def animate(frame):
        """Update the animation for each frame."""
        # Update ball position
        ball.set_center((positions_x[frame], positions_y[frame]))
        # Update trail (show path up to current frame)
        trail.set_data(positions_x[: frame + 1], positions_y[: frame + 1])
        # Update text displays
        time_text.set_text(f"Time: {times[frame]:.2f} s")
        height_text.set_text(f"Height: {max(0, positions_y[frame]):.2f} m")
        return ball, trail, time_text, height_text

    # Create the animation
    anim = animation.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=len(positions_x),
        interval=50,  # 50ms between frames (20 FPS)
        blit=True,
        repeat=True,
    )

    plt.tight_layout()
    plt.show()