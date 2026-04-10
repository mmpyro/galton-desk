import argparse
import threading
import queue
import sys
from random import random
import matplotlib.pyplot as plt
import numpy as np
from src.physics.vector import Vector
from src.simulation.point import Point
from src.simulation.galton_board import GaltonBoard
from src.animation.galton_animation import animate_galton


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Galton Board Simulation")
    parser.add_argument("--num_rows", type=int, default=7, help="Number of rows of pegs")
    parser.add_argument("--peg_radius", type=float, default=2, help="Radius of each peg")
    parser.add_argument("--absorption", type=float, default=0.3, help="Energy absorption factor on collision")
    parser.add_argument("--dt", type=float, default=0.05, help="Simulation time step")
    parser.add_argument("--mass", type=float, default=0.001, help="Mass of the falling object")
    parser.add_argument("--radius", type=float, default=0.5, help="Radius of the falling object")
    parser.add_argument("--num_balls", type=int, default=100, help="Number of falling objects")
    parser.add_argument("--animation", action="store_true", help="Animate the simulation")
    args = parser.parse_args()

    dt = args.dt
    g = -9.81
    sx = 90

    def acceleration(state: Vector) -> Vector:
        return Vector(0, g, 0)

    if args.animation:
        dx = random() * 0.5 - 0.25
        point = Point(args.mass, args.radius, Vector(dx, sx, 0), Vector(0, 0, 0), Vector(0, g, 0))
        board = GaltonBoard(
            num_rows=args.num_rows,
            peg_radius=args.peg_radius,
            absorption=args.absorption
        )
        result = board.simulate(point, dt, acceleration)
        animate_galton(result, point.radius)
    else:
        print(f"GIL enabled: {sys._is_gil_enabled()}")
        q = queue.Queue()
        threads = []
        chunks = [0] * 21
        def simulation():
            i =0
            results = []
            while i < args.num_balls:
                dx = random() * 0.5 - 0.25
                point = Point(args.mass, args.radius, Vector(dx, sx, 0), Vector(0, 0, 0), Vector(0, g, 0))
                board = GaltonBoard(
                    num_rows=args.num_rows,
                    peg_radius=args.peg_radius,
                    absorption=args.absorption
                )
                results.append(board.simulate(point, dt, acceleration).positions_x[-1])
                i += 1
            q.put(results)

        for _ in range(4):
            t = threading.Thread(target=simulation)
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        while not q.empty():
            for x in q.get():
                if -50 <= x <= 50:
                    chunk = int(x // 5 + 10)
                    if 0 <= chunk < len(chunks):
                        chunks[chunk] += 1

        print(chunks)
        # plot the result
        plt.bar(range(21), chunks)

        # Approximate with a normal distribution
        total_balls = sum(chunks)
        if total_balls > 0:
            x_range = np.arange(21)
            # Calculate mean and std dev of the distribution
            mu = np.sum(x_range * chunks) / total_balls
            sigma = np.sqrt(np.sum(chunks * (x_range - mu)**2) / total_balls)

            if sigma > 0:
                # Create a smooth x-axis for the curve
                x_plot = np.linspace(0, 20, 100)
                # Normal distribution formula
                y_plot = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_plot - mu) / sigma)**2)
                # Scale by total balls and bin width (which is 1 in terms of x_range)
                plt.plot(x_plot, y_plot * total_balls, color='red', linewidth=2, label='Normal Approximation')
                plt.legend()

        plt.show()
