import math
from src.physics.vector import Vector
from src.simulation.marble import Marble
from src.simulation.peg import Peg
from src.simulation.wall import LineWall


def resolve_marble_marble_collision(m1: Marble, m2: Marble) -> bool:
    """Resolve 2D rigid-body collision between two marbles with restitution, friction, and spin transfer."""
    diff = m2.position - m1.position
    d_sq = diff.length_sq
    r_sum = m1.radius + m2.radius
    
    if d_sq >= r_sum * r_sum or d_sq == 0:
        return False

    d = math.sqrt(d_sq)
    normal = diff / d
    overlap = r_sum - d

    # Positional separation weighted by mass
    total_mass = m1.mass + m2.mass
    w1 = m2.mass / total_mass
    w2 = m1.mass / total_mass

    if not m1.settled:
        m1.position = m1.position - normal * (overlap * w1)
    if not m2.settled:
        m2.position = m2.position + normal * (overlap * w2)

    # Contact points relative to centers
    r1 = normal * m1.radius
    r2 = normal * (-m2.radius)

    # Velocity at contact points
    v1_contact = m1.velocity + Vector.cross_z_vec(m1.angular_velocity, r1)
    v2_contact = m2.velocity + Vector.cross_z_vec(m2.angular_velocity, r2)
    v_rel = v2_contact - v1_contact

    v_normal = v_rel.dot(normal)
    if v_normal >= 0:
        return True  # Moving away from each other

    # Restitution and friction coefficients
    e = min(m1.restitution, m2.restitution)
    mu = math.sqrt(m1.friction * m2.friction)

    # Effective mass components
    inv_m1 = 1.0 / m1.mass if not m1.settled else 0.0
    inv_m2 = 1.0 / m2.mass if not m2.settled else 0.0
    inv_mass_sum = inv_m1 + inv_m2

    if inv_mass_sum == 0:
        return True

    j_n = -(1.0 + e) * v_normal / inv_mass_sum

    # Tangential friction & torque transfer
    v_tangent_vec = v_rel - normal * v_normal
    v_t_len = v_tangent_vec.length

    if v_t_len > 1e-6:
        tangent = v_tangent_vec / v_t_len
        # Tangential inverse mass including rotational inertia
        inv_inertia1 = 1.0 / m1.inertia if not m1.settled else 0.0
        inv_inertia2 = 1.0 / m2.inertia if not m2.settled else 0.0
        
        # r x tangent for 2D circles has magnitude equal to radius
        k_tangent = inv_mass_sum + (m1.radius ** 2) * inv_inertia1 + (m2.radius ** 2) * inv_inertia2
        j_t_unconstrained = -v_t_len / k_tangent

        # Coulomb friction limit
        j_t_max = mu * j_n
        j_t = max(-j_t_max, min(j_t_max, j_t_unconstrained))

        impulse = normal * j_n + tangent * j_t
    else:
        impulse = normal * j_n

    # Apply impulse to m1 and m2
    if not m1.settled:
        m1.velocity = m1.velocity - impulse * inv_m1
        torque1 = r1.cross_2d(-impulse)
        m1.angular_velocity += torque1 / m1.inertia

    if not m2.settled:
        m2.velocity = m2.velocity + impulse * inv_m2
        torque2 = r2.cross_2d(impulse)
        m2.angular_velocity += torque2 / m2.inertia

    return True


def resolve_marble_peg_collision(marble: Marble, peg: Peg) -> bool:
    """Resolve collision between marble and fixed peg with restitution, friction, and spin."""
    if marble.settled:
        return False

    diff = marble.position - peg.position
    d_sq = diff.length_sq
    r_sum = marble.radius + peg.radius

    if d_sq >= r_sum * r_sum or d_sq == 0:
        return False

    d = math.sqrt(d_sq)
    normal = diff / d
    overlap = r_sum - d

    # Positional separation
    marble.position = peg.position + normal * r_sum

    # Contact point vector from marble center
    r_m = normal * (-marble.radius)

    # Relative velocity at contact point (peg is static, w=0)
    v_contact = marble.velocity + Vector.cross_z_vec(marble.angular_velocity, r_m)
    v_normal = v_contact.dot(normal)

    if v_normal >= 0:
        return True

    e = min(marble.restitution, peg.restitution)
    mu = math.sqrt(marble.friction * peg.friction)

    # Normal impulse
    j_n = -(1.0 + e) * v_normal * marble.mass

    # Tangential friction
    v_tangent_vec = v_contact - normal * v_normal
    v_t_len = v_tangent_vec.length

    if v_t_len > 1e-6:
        tangent = v_tangent_vec / v_t_len
        # Tangential inverse mass for marble against fixed object: 1/m + r^2/I = 3.5/m
        k_tangent = 3.5 / marble.mass
        j_t_unconstrained = -v_t_len / k_tangent
        j_t_max = mu * j_n
        j_t = max(-j_t_max, min(j_t_max, j_t_unconstrained))

        impulse = normal * j_n + tangent * j_t
    else:
        impulse = normal * j_n

    marble.velocity = marble.velocity + impulse / marble.mass
    torque = r_m.cross_2d(impulse)
    marble.angular_velocity += torque / marble.inertia

    return True


def resolve_marble_wall_collision(marble: Marble, wall: LineWall) -> bool:
    """Resolve collision between marble and line segment wall with restitution, friction, and spin."""
    if marble.settled:
        return False

    closest = wall.closest_point(marble.position)
    diff = marble.position - closest
    d_sq = diff.length_sq

    if d_sq >= marble.radius * marble.radius:
        return False

    d = math.sqrt(d_sq)
    normal = diff / d if d > 0 else wall.normal
    overlap = marble.radius - d

    # Positional separation
    marble.position = closest + normal * marble.radius

    # Contact point vector from marble center
    r_m = normal * (-marble.radius)

    v_contact = marble.velocity + Vector.cross_z_vec(marble.angular_velocity, r_m)
    v_normal = v_contact.dot(normal)

    if v_normal >= 0:
        return True

    e = min(marble.restitution, wall.restitution)
    mu = math.sqrt(marble.friction * wall.friction)

    j_n = -(1.0 + e) * v_normal * marble.mass

    v_tangent_vec = v_contact - normal * v_normal
    v_t_len = v_tangent_vec.length

    if v_t_len > 1e-6:
        tangent = v_tangent_vec / v_t_len
        k_tangent = 3.5 / marble.mass
        j_t_unconstrained = -v_t_len / k_tangent
        j_t_max = mu * j_n
        j_t = max(-j_t_max, min(j_t_max, j_t_unconstrained))

        impulse = normal * j_n + tangent * j_t
    else:
        impulse = normal * j_n

    marble.velocity = marble.velocity + impulse / marble.mass
    torque = r_m.cross_2d(impulse)
    marble.angular_velocity += torque / marble.inertia

    return True
