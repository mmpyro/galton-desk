from src.physics.vector import Vector
from src.simulation.point import Point
from src.simulation.galton_board import GaltonBoard
from src.animation.galton_animation import animate_galton


if __name__ == "__main__":
    dt = 0.05
    g = -9.81

    def acceleration(state: Vector) -> Vector:
        return Vector(0, g, 0)

    point = Point(0.001, 0.5, Vector(0.1, 100, 0), Vector(0, 0, 0), Vector(0, g, 0))
    board = GaltonBoard()

    result = board.simulate(point, dt, acceleration)
    animate_galton(result, point.radius)
