from src.physics.vector import Vector
from src.simulation.point import Point


class Sphere(object):
  def __init__(self, radius: float, position: Vector, absorption: float = 1.0):
    self.__radius = radius
    self.__position = position
    self.__absorption = absorption
  
  @property
  def radius(self) -> float:
    return self.__radius

  @property
  def position(self) -> Vector:
    return self.__position
  
  @position.setter
  def position(self, value: Vector) -> None:
    self.__position = value

  @property
  def absorption(self) -> float:
    return self.__absorption

  @absorption.setter
  def absorption(self, value: float) -> None:
    self.__absorption = value

  def __repr__(self):
    return f"Sphere({self.__radius}, {self.__position}, {self.__absorption})"

  def is_colliding(self, point: Point) -> bool:
    return (self.position - point.position).length - self.radius - point.radius < 0
