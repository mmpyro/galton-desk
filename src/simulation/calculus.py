from src.simulation.point import Point
from src.physics.vector import Vector
from src.simulation.sphere import Sphere


def colision(point: Point, sphere: Sphere) -> None:
    d = (sphere.position - point.position ).length
    n = (sphere.position - point.position).normalize()
    z = d - sphere.radius - point.radius
    point.position = point.position + (n * z)

    vn = n * (n*point.velocity)
    vt = point.velocity - vn
    point.velocity = vt - (vn * sphere.absorption)
