import random
import math
import numpy as np
from src.physics.vector import Vector
from src.simulation.marble import Marble
from src.simulation.peg import Peg
from src.simulation.wall import LineWall
from src.simulation.collisions import (
    resolve_marble_marble_collision,
    resolve_marble_peg_collision,
    resolve_marble_wall_collision,
)
from src.stats.statistics import GaltonStats


class GaltonBoardSimulation(object):
    """Full Galton Board simulation with rigid body physics, spatial partitioning, micro-imperfections, funnel dynamics, and bin stacking."""

    def __init__(
        self,
        num_rows: int = 8,
        num_balls: int = 150,
        peg_radius: float = 1.2,
        marble_radius: float = 0.8,
        restitution: float = 0.70,
        friction: float = 0.20,
        peg_imperfection: float = 0.005,
        spawn_rate: int = 2,  # spawn 1 ball every N substeps
        horizontal_spacing: float = 5.0,
        vertical_spacing: float = 4.33,  # sqrt(3)/2 * horizontal_spacing
    ):
        self.num_rows = num_rows
        self.num_balls = num_balls
        self.peg_radius = peg_radius
        self.marble_radius = marble_radius
        self.restitution = restitution
        self.friction = friction
        self.peg_imperfection = peg_imperfection
        self.spawn_rate = spawn_rate
        self.horizontal_spacing = horizontal_spacing
        self.vertical_spacing = vertical_spacing

        # Board dimensions
        self.funnel_top_y = 75.0
        self.funnel_throat_y = 55.0
        self.peg_top_y = 48.0
        self.bin_top_y = self.peg_top_y - (self.num_rows - 1) * self.vertical_spacing - 4.0
        self.bin_bottom_y = self.bin_top_y - 25.0

        # Construct board elements
        self.pegs: list[Peg] = self._build_pegs()
        self.walls: list[LineWall] = self._build_walls()
        self.num_bins = self.num_rows + 1
        self.bin_width = self.horizontal_spacing
        self.bin_lefts = [
            -0.5 * self.num_bins * self.bin_width + i * self.bin_width
            for i in range(self.num_bins)
        ]
        self.bin_centers = [left + 0.5 * self.bin_width for left in self.bin_lefts]
        self.bin_counts = [0] * self.num_bins

        # Pre-index pegs by vertical Bands for O(1) candidate pruning
        self.peg_reach = self.peg_radius + self.marble_radius + 0.5
        self.pegs_by_y: list[tuple[float, Peg]] = [
            (peg.position.y, peg) for peg in self.pegs
        ]

        # Spatial grid size for marble-marble collision hashing
        self.cell_size = 2.5 * self.marble_radius

        # Marbles management
        self.marbles: list[Marble] = []
        self.spawned_count = 0
        self.substep_counter = 0

        # Stats engine
        self.stats = GaltonStats(self.bin_centers, self.bin_width, self.num_rows)

    def _build_pegs(self) -> list[Peg]:
        """Build staggered triangular peg grid with micro-imperfections (±0.5% offset)."""
        pegs = []
        random.seed(42)  # Deterministic micro-imperfections for authentic reproducibility
        
        for row in range(self.num_rows):
            num_pegs = row + 1
            row_width = (num_pegs - 1) * self.horizontal_spacing
            start_x = -row_width / 2.0
            y = self.peg_top_y - row * self.vertical_spacing

            for p in range(num_pegs):
                x = start_x + p * self.horizontal_spacing
                max_offset = self.peg_imperfection * self.horizontal_spacing
                dx = random.uniform(-max_offset, max_offset)
                dy = random.uniform(-max_offset, max_offset)
                
                peg = Peg(
                    nominal_position=Vector(x, y, 0.0),
                    radius=self.peg_radius,
                    offset=Vector(dx, dy, 0.0),
                    restitution=self.restitution,
                    friction=self.friction,
                )
                pegs.append(peg)

        return pegs

    def _build_walls(self) -> list[LineWall]:
        """Construct physical funnel walls, outer container walls, bin vertical dividers, and floor."""
        walls = []

        # 1. Funnel Walls
        throat_half_width = max(1.5 * self.marble_radius, 0.7 * self.horizontal_spacing)
        funnel_top_half_width = 0.5 * (self.num_rows + 2) * self.horizontal_spacing + 5.0

        walls.append(LineWall(
            Vector(-funnel_top_half_width, self.funnel_top_y, 0.0),
            Vector(-throat_half_width, self.funnel_throat_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="funnel_left",
        ))
        walls.append(LineWall(
            Vector(throat_half_width, self.funnel_throat_y, 0.0),
            Vector(funnel_top_half_width, self.funnel_top_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="funnel_right",
        ))
        walls.append(LineWall(
            Vector(-throat_half_width, self.funnel_throat_y, 0.0),
            Vector(-throat_half_width, self.peg_top_y + 3.0, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="neck_left",
        ))
        walls.append(LineWall(
            Vector(throat_half_width, self.peg_top_y + 3.0, 0.0),
            Vector(throat_half_width, self.funnel_throat_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="neck_right",
        ))

        # 2. Sloped side guide walls & Bin outer walls
        outer_half_width = 0.5 * (self.num_rows + 1) * self.horizontal_spacing

        walls.append(LineWall(
            Vector(-throat_half_width, self.peg_top_y + 3.0, 0.0),
            Vector(-outer_half_width, self.bin_top_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="side_guide_left",
        ))
        walls.append(LineWall(
            Vector(throat_half_width, self.peg_top_y + 3.0, 0.0),
            Vector(outer_half_width, self.bin_top_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="side_guide_right",
        ))
        walls.append(LineWall(
            Vector(-outer_half_width, self.bin_top_y, 0.0),
            Vector(-outer_half_width, self.bin_bottom_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="outer_left",
        ))
        walls.append(LineWall(
            Vector(outer_half_width, self.bin_bottom_y, 0.0),
            Vector(outer_half_width, self.bin_top_y, 0.0),
            restitution=self.restitution,
            friction=self.friction,
            name="outer_right",
        ))

        # 3. Bin Vertical Dividers
        num_dividers = self.num_rows + 2
        for i in range(num_dividers):
            div_x = -outer_half_width + i * self.horizontal_spacing
            walls.append(LineWall(
                Vector(div_x, self.bin_top_y, 0.0),
                Vector(div_x, self.bin_bottom_y, 0.0),
                restitution=0.40,
                friction=0.40,
                name=f"divider_{i}",
            ))

        # 4. Bin Floor
        walls.append(LineWall(
            Vector(-outer_half_width, self.bin_bottom_y, 0.0),
            Vector(outer_half_width, self.bin_bottom_y, 0.0),
            restitution=0.30,
            friction=0.50,
            name="floor",
        ))

        return walls

    def spawn_marble(self) -> None:
        """Spawn a new marble at the top of the funnel with Gaussian noise."""
        if self.spawned_count >= self.num_balls:
            return

        x0 = random.gauss(0.0, 0.8)
        y0 = self.funnel_top_y - random.uniform(0.0, 2.0)
        vx0 = random.gauss(0.0, 0.3)
        vy0 = random.gauss(-2.0, 0.5)

        marble = Marble(
            id_=self.spawned_count + 1,
            position=Vector(x0, y0, 0.0),
            velocity=Vector(vx0, vy0, 0.0),
            radius=self.marble_radius,
            mass=0.05,
            restitution=self.restitution,
            friction=self.friction,
        )
        self.marbles.append(marble)
        self.spawned_count += 1

    def step_physics(self, dt: float, g: float = -9.81) -> None:
        """Execute one physics substep with O(N) spatial partitioning optimization."""
        self.substep_counter += 1
        if self.substep_counter % self.spawn_rate == 0:
            self.spawn_marble()

        gravity = Vector(0.0, g, 0.0)
        active_marbles = [m for m in self.marbles if not m.settled]

        if not active_marbles:
            return

        # 1. Integration & Motion update
        for marble in active_marbles:
            marble.update_physics(gravity, dt)

        # 2. Resolve Marble-Wall Collisions
        for marble in active_marbles:
            for wall in self.walls:
                resolve_marble_wall_collision(marble, wall)

        # 3. Pruned Marble-Peg Collisions (O(N) vertical band filtering)
        for marble in active_marbles:
            my = marble.position.y
            for peg_y, peg in self.pegs_by_y:
                if abs(peg_y - my) <= self.peg_reach:
                    resolve_marble_peg_collision(marble, peg)

        # 4. Spatial Grid Hashing for Marble-Marble Collisions
        grid: dict[tuple[int, int], list[Marble]] = {}
        for marble in active_marbles:
            cx = int(math.floor(marble.position.x / self.cell_size))
            cy = int(math.floor(marble.position.y / self.cell_size))
            cell_key = (cx, cy)
            if cell_key not in grid:
                grid[cell_key] = []
            grid[cell_key].append(marble)

        processed_pairs = set()
        neighbor_offsets = (
            (-1, -1), (0, -1), (1, -1),
            (-1,  0), (0,  0), (1,  0),
            (-1,  1), (0,  1), (1,  1),
        )

        for (cx, cy), cell_marbles in grid.items():
            for m1 in cell_marbles:
                for dx, dy in neighbor_offsets:
                    neighbor_key = (cx + dx, cy + dy)
                    if neighbor_key in grid:
                        for m2 in grid[neighbor_key]:
                            if m1.id < m2.id:
                                pair_key = (m1.id, m2.id)
                                if pair_key not in processed_pairs:
                                    processed_pairs.add(pair_key)
                                    resolve_marble_marble_collision(m1, m2)

        # 5. Settling Condition inside capture bins
        for marble in active_marbles:
            if marble.position.y <= self.bin_top_y + marble.radius:
                for b_idx in range(self.num_bins):
                    left = self.bin_lefts[b_idx]
                    right = left + self.bin_width
                    if left <= marble.position.x <= right:
                        # Immediate settle if near bottom or low speed
                        if marble.velocity.length < 3.0 or marble.position.y <= self.bin_bottom_y + 3.0:
                            marble.settled = True
                            marble.settled_bin_index = b_idx
                            marble.velocity = Vector(0.0, 0.0, 0.0)
                            marble.angular_velocity = 0.0
                            self.bin_counts[b_idx] += 1
                        break
                # Fallthrough safeguard: if marble drops below floor, auto-settle to nearest bin
                if not marble.settled and marble.position.y <= self.bin_bottom_y + 1.0:
                    b_idx = min(self.num_bins - 1, max(0, int((marble.position.x - self.bin_lefts[0]) / self.bin_width)))
                    marble.settled = True
                    marble.settled_bin_index = b_idx
                    marble.velocity = Vector(0.0, 0.0, 0.0)
                    marble.angular_velocity = 0.0
                    self.bin_counts[b_idx] += 1

    def get_statistics(self) -> dict:
        """Compute current live statistical overlay dict."""
        return self.stats.compute(self.bin_counts)
