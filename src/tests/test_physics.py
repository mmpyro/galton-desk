import pytest
import math
from src.physics.vector import Vector
from src.simulation.marble import Marble
from src.simulation.peg import Peg
from src.simulation.wall import LineWall
from src.simulation.collisions import (
    resolve_marble_marble_collision,
    resolve_marble_peg_collision,
    resolve_marble_wall_collision,
)
from src.simulation.galton_board import GaltonBoardSimulation


def test_marble_marble_headon_collision():
    # Two overlapping marbles moving towards each other along x-axis
    m1 = Marble(1, Vector(-0.9, 0.0, 0.0), Vector(5.0, 0.0, 0.0), radius=1.0, restitution=0.8, friction=0.2)
    m2 = Marble(2, Vector(0.9, 0.0, 0.0), Vector(-5.0, 0.0, 0.0), radius=1.0, restitution=0.8, friction=0.2)

    collided = resolve_marble_marble_collision(m1, m2)
    assert collided is True
    # Position separation should push centers to >= 2.0 apart
    assert (m2.position - m1.position).length >= 2.0
    # After collision, m1 should move left (negative x vel) and m2 right (positive x vel)
    assert m1.velocity.x < 0
    assert m2.velocity.x > 0


def test_marble_peg_glancing_collision_transfers_spin():
    # Overlapping marble hitting peg off-center -> glancing collision transfers angular velocity (spin)
    peg = Peg(Vector(0.0, 0.0, 0.0), radius=1.5, restitution=0.7, friction=0.3)
    marble = Marble(1, Vector(-1.5, 1.5, 0.0), Vector(5.0, 0.0, 0.0), radius=1.0, restitution=0.7, friction=0.3)

    initial_w = marble.angular_velocity
    collided = resolve_marble_peg_collision(marble, peg)
    assert collided is True
    # Angular velocity should change due to tangential friction torque
    assert marble.angular_velocity != initial_w


def test_marble_wall_reflection():
    wall = LineWall(Vector(-10.0, 0.0, 0.0), Vector(10.0, 0.0, 0.0), restitution=0.7, friction=0.2)
    marble = Marble(1, Vector(0.0, 0.5, 0.0), Vector(0.0, -5.0, 0.0), radius=1.0, restitution=0.7)

    collided = resolve_marble_wall_collision(marble, wall)
    assert collided is True
    # Positional separation above wall (y > 0)
    assert marble.position.y >= 1.0
    # Velocity reflected upwards (y > 0)
    assert marble.velocity.y > 0


def test_galton_board_micro_imperfections():
    sim = GaltonBoardSimulation(num_rows=5, peg_imperfection=0.005)
    # Check that pegs have small non-zero micro-offsets
    offsets = [peg.offset.length for peg in sim.pegs]
    assert any(off > 0 for off in offsets)
    # Check component-wise offset is bounded by ±0.5% of horizontal spacing
    max_allowed = 0.005 * sim.horizontal_spacing
    assert all(abs(peg.offset.x) <= max_allowed + 1e-9 for peg in sim.pegs)
    assert all(abs(peg.offset.y) <= max_allowed + 1e-9 for peg in sim.pegs)
