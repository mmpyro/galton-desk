import pytest
import math
from src.physics.vector import Vector


@pytest.mark.parametrize("x,y", [(0,0), (1,2)])
def test_Vector(x, y):
  # Given
  v1 = Vector(x, y)
  
  #Then
  assert v1.x == x
  assert v1.y == y
  

def test_add_Vector():
  # Given
  v1 = Vector(1, 1)
  v2 = Vector(2, 2)

  # When
  v3 = v1 + v2

  # Then
  assert v3.x == 3
  assert v3.y == 3


def test_sub_Vector():
  # Given
  v1 = Vector(1, 1)
  v2 = Vector(2, 5)

  # When
  v3 = v2 - v1

  # Then
  assert v3.x == 1
  assert v3.y == 4
  
@pytest.mark.parametrize('k,x,y', [(2, 4.0, 6.0), (2.0, 4.0, 6.0)])
def test_scalar_mul(k, x, y):
  # Given
  v1 = Vector(2, 3)

  # When
  v3 = k*v1

  # Then
  assert v3.x == x
  assert v3.y == y


def test_dot_product():
  # Given
  v1 = Vector(1, 1)
  v2 = Vector(2, 5)

  # When
  dot = v2 * v1

  # Then
  assert dot == 7


@pytest.mark.parametrize('x,y,result', [(0,0,0), (1,1,math.sqrt(2)), (3,4,5)])
def test_vector_length(x,y, result):
  # Given
  v1 = Vector(x, y)
  
  # When
  l = v1.length
  
  #Then
  assert l == result
