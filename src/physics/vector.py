import math


class Vector(object):
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.__x = float(x)
        self.__y = float(y)
        self.__z = float(z)

    @property
    def x(self) -> float:
        return self.__x

    @property
    def y(self) -> float:
        return self.__y

    @property
    def z(self) -> float:
        return self.__z

    @property
    def length_sq(self) -> float:
        return self.__x**2 + self.__y**2 + self.__z**2

    @property
    def length(self) -> float:
        return math.sqrt(self.length_sq)

    def dot(self, vector: 'Vector') -> float:
        return self.__x * vector.x + self.__y * vector.y + self.__z * vector.z

    def cross_2d(self, vector: 'Vector') -> float:
        """2D cross product scalar (z-component of 3D cross product): self x vector."""
        return self.__x * vector.y - self.__y * vector.x

    @staticmethod
    def cross_z_vec(w: float, v: 'Vector') -> 'Vector':
        """Cross product of z-axis scalar w and 2D vector v: (w * k) x v = (-w*v.y, w*v.x, 0)."""
        return Vector(-w * v.y, w * v.x, 0.0)

    def distance_to(self, vector: 'Vector') -> float:
        return (self - vector).length

    def normalize(self) -> 'Vector':
        d = self.length
        if d == 0:
            return Vector(0.0, 0.0, 0.0)
        return Vector(self.__x / d, self.__y / d, self.__z / d)

    def __add__(self, vector: 'Vector') -> 'Vector':
        return Vector(self.__x + vector.x, self.__y + vector.y, self.__z + vector.z)

    def __sub__(self, vector: 'Vector') -> 'Vector':
        return Vector(self.__x - vector.x, self.__y - vector.y, self.__z - vector.z)

    def __neg__(self) -> 'Vector':
        return Vector(-self.__x, -self.__y, -self.__z)

    def __mul__(self, item):
        if isinstance(item, (int, float)):
            return Vector(self.__x * item, self.__y * item, self.__z * item)
        elif isinstance(item, Vector):
            return self.dot(item)
        else:
            raise TypeError(f"Unsupported type: {type(item)}. Supported types are int, float, Vector")

    def __rmul__(self, item):
        return self.__mul__(item)

    def __truediv__(self, scalar: float) -> 'Vector':
        return Vector(self.__x / scalar, self.__y / scalar, self.__z / scalar)

    def __repr__(self) -> str:
        return f"Vector({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"

