from src.physics.vector import Vector


class LineWall(object):
    """Finite 2D line segment obstacle: start p1 to end p2 with thickness and friction."""

    def __init__(
        self,
        p1: Vector,
        p2: Vector,
        restitution: float = 0.65,
        friction: float = 0.25,
        name: str = "wall",
    ):
        self.p1 = p1
        self.p2 = p2
        self.restitution = float(restitution)
        self.friction = float(friction)
        self.name = name

        # Vector along wall segment
        segment = p2 - p1
        self.length = segment.length
        if self.length > 0:
            self.tangent = segment.normalize()
            # Unit normal pointing outward (left-hand normal in 2D)
            self.normal = Vector(-self.tangent.y, self.tangent.x, 0.0)
        else:
            self.tangent = Vector(1.0, 0.0, 0.0)
            self.normal = Vector(0.0, 1.0, 0.0)

    def closest_point(self, point: Vector) -> Vector:
        """Find the closest point on the line segment to a given point."""
        if self.length == 0:
            return self.p1

        v = point - self.p1
        t = v.dot(self.tangent)
        t_clamped = max(0.0, min(self.length, t))
        return self.p1 + self.tangent * t_clamped

    def __repr__(self) -> str:
        return f"LineWall('{self.name}', p1={self.p1}, p2={self.p2})"
