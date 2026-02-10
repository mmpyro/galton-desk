from src.physics.vector import Vector


class Point(object):
    def __init__(self,mass: float, radius: float, position: Vector, velocity: Vector, force: Vector):
        self.__mass = mass
        self.__position = position
        self.__velocity = velocity
        self.__force = force
        self.__radius = radius

    def __repr__(self) -> str:
        return f"Point(mass={self.__mass}, radius={self.__radius}, position={self.__position}, velocity={self.__velocity}, force={self.__force})"

    @property
    def force(self) -> Vector:
        return self.__force

    @force.setter
    def force(self, force: Vector) -> None:
        self.__force = force

    @property
    def velocity(self) -> Vector:
        return self.__velocity

    @velocity.setter
    def velocity(self, velocity: Vector) -> None:
        self.__velocity = velocity

    @property
    def position(self) -> Vector:
        return self.__position

    @position.setter
    def position(self, position: Vector) -> None:
        self.__position = position

    @property
    def mass(self) -> float:
        return self.__mass

    @property
    def radius(self) -> float:
        return self.__radius
