from dataclasses import dataclass, field
from typing import Callable

from src.physics.vector import Vector
from src.physics.calculus import rk4
from src.simulation.calculus import colision
from src.simulation.point import Point
from src.simulation.sphere import Sphere


@dataclass
class SimulationResult:
    """Holds the output of a Galton-board simulation run."""
    positions_x: list[float] = field(default_factory=list)
    positions_y: list[float] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    spheres: list[Sphere] = field(default_factory=list)


class GaltonBoard:
    """Builds a triangular peg layout and runs a point-particle simulation."""

    def __init__(
        self,
        num_rows: int = 7,
        peg_radius: float = 2,
        horizontal_spacing: float = 8,
        vertical_spacing: float = 10,
        top_y: float = 80,
        absorption: float = 0.4,
    ):
        self.num_rows = num_rows
        self.peg_radius = peg_radius
        self.horizontal_spacing = horizontal_spacing
        self.vertical_spacing = vertical_spacing
        self.top_y = top_y
        self.absorption = absorption

        self.spheres: list[Sphere] = self._build_pegs()

    def _build_pegs(self) -> list[Sphere]:
        """Create a triangular arrangement of pegs."""
        spheres: list[Sphere] = []
        for row in range(self.num_rows):
            num_pegs = row + 1
            row_width = (num_pegs - 1) * self.horizontal_spacing
            start_x = -row_width / 2
            y = self.top_y - row * self.vertical_spacing

            for peg in range(num_pegs):
                x = start_x + peg * self.horizontal_spacing
                sphere = Sphere(self.peg_radius, Vector(x, y, 0), self.absorption)
                spheres.append(sphere)
        return spheres

    def simulate(
        self,
        point: Point,
        dt: float,
        acceleration: Callable[[Vector], Vector],
    ) -> SimulationResult:
        """Run the simulation until the point falls below y = 0.

        Returns a ``SimulationResult`` containing the recorded trajectory.
        """
        t = 0.0
        result = SimulationResult(
            positions_x=[point.position.x],
            positions_y=[point.position.y],
            times=[t],
            spheres=self.spheres,
        )

        while point.position.y > 0:
            dv = rk4(acceleration, point.velocity, dt)
            point.velocity = point.velocity + dv
            dr = point.velocity * dt
            point.position = point.position + dr

            for sphere in self.spheres:
                if sphere.is_colliding(point):
                    colision(point, sphere)

            t += dt
            result.positions_x.append(point.position.x)
            result.positions_y.append(point.position.y)
            result.times.append(t)

        return result
