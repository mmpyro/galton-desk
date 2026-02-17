from src.simulation.point import Point
from src.physics.vector import Vector
from src.simulation.sphere import Sphere


def colision(point: Point, sphere: Sphere) -> None:
    diff = (sphere.position - point.position)
    d = diff.length
    if d - sphere.radius - point.radius < 0:
        n = diff.normalize()
        z = d - sphere.radius - point.radius
        point.position = point.position + (n * z)

        v_dot_n = n * point.velocity
        if v_dot_n > 0:
            vn = n * v_dot_n
            vt = point.velocity - vn
            point.velocity = vt - (vn * sphere.absorption)
