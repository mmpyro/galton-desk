import argparse
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
from src.simulation.galton_board import GaltonBoardSimulation
from src.animation.galton_animation import run_live_galton_simulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Physically Authentic Galton Board Simulation & Live Statistical Overlay"
    )
    parser.add_argument("--num_rows", type=int, default=8, help="Number of rows of pegs (default: 8)")
    parser.add_argument("--num_balls", type=int, default=150, help="Total number of marbles to drop (default: 150)")
    parser.add_argument("--peg_radius", type=float, default=1.2, help="Radius of each peg (default: 1.2)")
    parser.add_argument("--marble_radius", type=float, default=0.8, help="Radius of falling marbles (default: 0.8)")
    parser.add_argument("--restitution", type=float, default=0.70, help="Coefficient of restitution e in [0.65, 0.75] (default: 0.70)")
    parser.add_argument("--friction", type=float, default=0.20, help="Tangential friction coefficient mu (default: 0.20)")
    parser.add_argument("--peg_imperfection", type=float, default=0.005, help="Peg position micro-imperfection offset fraction (default: 0.005)")
    parser.add_argument("--substeps", type=int, default=12, help="Physics substeps per animation frame (default: 12)")
    parser.add_argument("--dt", type=float, default=0.01, help="Physics substep dt (default: 0.01)")
    parser.add_argument("--no-animation", action="store_true", help="Run in headless fast-forward mode without live window")

    args = parser.parse_args()

    print(f"==========================================================")
    print(f" Galton Board (Bean Machine) Live Physical Experiment")
    print(f"==========================================================")
    print(f"  Rows of Pegs        : {args.num_rows}")
    print(f"  Total Marbles       : {args.num_balls}")
    print(f"  Restitution (e)     : {args.restitution:.2f}")
    print(f"  Friction (µ)        : {args.friction:.2f}")
    print(f"  Peg Imperfection    : ±{args.peg_imperfection * 100:.1f}%")
    print(f"==========================================================")

    sim = GaltonBoardSimulation(
        num_rows=args.num_rows,
        num_balls=args.num_balls,
        peg_radius=args.peg_radius,
        marble_radius=args.marble_radius,
        restitution=args.restitution,
        friction=args.friction,
        peg_imperfection=args.peg_imperfection,
    )

    if not args.no_animation:
        run_live_galton_simulation(sim, substeps_per_frame=args.substeps, dt=args.dt)
    else:
        print("\nRunning headless physics simulation to completion...")
        start_t = time.perf_counter()
        substeps = 0
        max_substeps = args.num_balls * 300
        inactive_counter = 0
        last_settled = 0

        while substeps < max_substeps:
            sim.step_physics(args.dt)
            substeps += 1

            current_settled = sum(1 for m in sim.marbles if m.settled)
            if sim.spawned_count >= sim.num_balls:
                if current_settled == sim.spawned_count:
                    break
                if current_settled > 0:
                    if current_settled == last_settled:
                        inactive_counter += 1
                        if inactive_counter > 500:
                            break
                    else:
                        inactive_counter = 0
                        last_settled = current_settled

        elapsed = time.perf_counter() - start_t
        st = sim.get_statistics()

        print(f"\nCompleted in {elapsed:.3f} seconds ({substeps} physics substeps).")
        print("\n--- FINAL EXPERIMENT STATISTICS ---")
        print(f"Settled Marbles (N) : {st['total_N']} / {args.num_balls}")
        print(f"Empirical Mean (μ)  : {st['mean']:.4f}")
        print(f"Variance (σ²)       : {st['variance']:.4f}")
        print(f"Std Deviation (σ)   : {st['std_dev']:.4f}")
        print(f"Skewness            : {st['skewness']:.4f}")
        print(f"Chi-Square (χ²)     : {st['chi2_stat']:.4f}")
        print(f"Goodness-of-Fit p   : {st['p_value']:.4e}")
        print(f"Bin Counts          : {sim.bin_counts}")


if __name__ == "__main__":
    main()
