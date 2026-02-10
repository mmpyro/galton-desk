import math


class Vector(object):
  def __init__(self, x: float = 0.0, y : float = 0.0, z : float = 0.0) -> None:
    self.__x = x
    self.__y = y
    self.__z = z
  
  @property
  def length(self) -> float:
    return math.sqrt(self.__x**2 + self.__y**2 + self.__z**2)
  
  @property
  def x(self) -> float:
    return self.__x
  
  @property
  def y(self) -> float:
    return self.__y
  
  @property
  def z(self) -> float:
    return self.__z
  
  def __add__(self, vector: 'Vector') -> 'Vector':
    return Vector(self.__x + vector.x, self.__y + vector.y, self.__z + vector.z)

  def __sub__(self, vector: 'Vector') -> 'Vector':
    return Vector(self.__x - vector.x, self.__y - vector.y, self.__z - vector.z)

  def __mul__(self, item):
    if isinstance(item, int) or isinstance(item, float):
      return Vector(self.__x * item, self.__y * item, self.__z * item)
    elif isinstance(item, Vector):
      return (self.__x * item.x) + (self.__y * item.y) + (self.__z * item.z)
    else:
      raise TypeError(f"Unsupported type: {type(item)}. Supported types are int, float, Vector")

  def __rmul__(self, item):
    return self.__mul__(item)

  def __repr__(self) -> str:
    return f"Vector({self.x}, {self.y}, {self.z})"

  def normalize(self) -> 'Vector':
    d = self.length
    return Vector(self.x, self.y, self.z) * (1.0/d)
