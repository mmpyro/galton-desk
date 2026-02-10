from typing import Callable
from src.physics.vector import Vector


def euler(f: Vector, h: float) -> Vector:
    """
    Euler's method (1st order) integration.
    
    Args:
        f: The derivative (e.g., acceleration)
        h: Time step
    
    Returns:
        The change in state (e.g., velocity change)
    """
    return f * h


def rk4(f: Callable[[Vector], Vector], state: Vector, h: float) -> Vector:
    """
    Runge-Kutta 4th order integration method.
    
    This is a general implementation that accepts a derivative function,
    allowing it to handle state-dependent forces (springs, drag, etc.).
    
    Args:
        f: A function that computes the derivative given the current state.
           For example, f(position) -> acceleration, or f(velocity) -> force/mass
        state: The current state (e.g., position or velocity)
        h: Time step
    
    Returns:
        The change in state over the time step
    
    Example usage for a spring force (F = -k*x):
        k = 10  # spring constant
        m = 1   # mass
        def acceleration(position: Vector) -> Vector:
            return position * (-k / m)
        
        dv = rk4(acceleration, position, dt)
        velocity = velocity + dv
    """
    k1 = f(state)
    k2 = f(state + k1 * (h / 2))
    k3 = f(state + k2 * (h / 2))
    k4 = f(state + k3 * h)
    
    return (k1 + k2 * 2 + k3 * 2 + k4) * (h / 6)
