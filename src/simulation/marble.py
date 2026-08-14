import math
from src.physics.vector import Vector


class Marble(object):
    """Rigid-body 2D marble/ball with linear and rotational dynamics."""

    def __init__(
        self,
        id_: int,
        position: Vector,
        velocity: Vector = None,
        radius: float = 1.0,
        mass: float = 0.05,
        restitution: float = 0.70,
        friction: float = 0.20,
    ):
        self.id = id_
        self.position = position
        self.velocity = velocity if velocity is not None else Vector(0.0, 0.0, 0.0)
        self.angle = 0.0  # orientation angle in radians
        self.angular_velocity = 0.0  # rad/s (spin around z-axis)
        self.radius = float(radius)
        self.mass = float(mass)
        self.restitution = float(restitution)
        self.friction = float(friction)
        # Moment of inertia for a solid sphere: I = 2/5 * m * r^2
        self.inertia = 0.4 * self.mass * (self.radius ** 2)

        self.settled = False
        self.settled_bin_index = None
        self.settled_time = None

    def update_physics(self, acceleration: Vector, dt: float) -> None:
        """Update linear velocity, position, angle, and angular velocity."""
        if self.settled:
            self.velocity = Vector(0.0, 0.0, 0.0)
            self.angular_velocity = 0.0
            return

        # Semi-implicit Euler integration for stability
        self.velocity = self.velocity + acceleration * dt
        self.position = self.position + self.velocity * dt
        self.angle += self.angular_velocity * dt

        # Rotational damping / rolling friction
        self.angular_velocity *= (1.0 - 0.2 * dt)

    def __repr__(self) -> str:
        return f"Marble(id={self.id}, pos={self.position}, vel={self.velocity}, w={self.angular_velocity:.2f})"
