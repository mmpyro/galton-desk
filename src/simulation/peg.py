from src.physics.vector import Vector


class Peg(object):
    """Fixed circular obstacle (peg) with physical micro-imperfections."""

    def __init__(
        self,
        nominal_position: Vector,
        radius: float = 1.5,
        offset: Vector = None,
        restitution: float = 0.70,
        friction: float = 0.20,
    ):
        self.nominal_position = nominal_position
        self.offset = offset if offset is not None else Vector(0.0, 0.0, 0.0)
        self.position = nominal_position + self.offset
        self.radius = float(radius)
        self.restitution = float(restitution)
        self.friction = float(friction)

    def __repr__(self) -> str:
        return f"Peg(pos={self.position}, r={self.radius})"
