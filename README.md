# Galton Board Simulation

This project simulates a Galton Board (also known as a bean machine), where balls drop through a grid of pegs and accumulate in bins at the bottom, typically forming a normal distribution.

## Features
- **Multithreaded Simulation**: Runs multiple simulations in parallel to speed up large-scale data collection.
- **Physics-Based**: Uses a custom physics engine to calculate ball trajectories and collisions with pegs.
- **Visualization**: Supports both real-time animation of a single ball and static histogram plotting for large datasets.

## Usage

### Run Simulation (Data Mode)
To run the simulation and see the distribution histogram:
```bash
python3 main.py --num_balls 100
```

### Run Animation
To see a single ball navigating the board:
```bash
python3 main.py --animation
```

## Data Processing: The Binning Formula

The simulation tracks the final horizontal position (`x`) of each ball. To visualize this data in a histogram, these continuous values are mapped into discrete bins using the following formula:

```python
chunk = int(x // 5 + 10)
```

### How it works:
1.  **Scaling (`x // 5`)**: We group the x-coordinates into buckets that are 5 units wide. Using floor division ensures that values are quantized into integer steps.
2.  **Offset/Centering (`+ 10`)**: The board is centered at $x=0$. Since list indices cannot be negative, we add 10 to shift the range.
    *   A value of **-50** maps to index **0**.
    *   A value of **0** maps to index **10**.
    *   A value of **50** maps to index **20**.

### Mapping Table

| X Value Range | Math Logic (`x // 5 + 10`) | Chunk Index |
| :--- | :--- | :--- |
| **-50.0 to -45.1** | `-10 + 10` | **0** |
| **-5.0 to -0.1** | `-1 + 10` | **9** |
| **0.0 to 4.9** | `0 + 10` | **10** (Center) |
| **45.0 to 49.9** | `9 + 10` | **19** |
| **50.0** | `10 + 10` | **20** |

3.  **Indexing**: This maps the range of **[-50, 50]** to indices **[0, 20]**, matching the 21 slots initialized in our results list.

## Requirements
- Python 3.x
- Matplotlib (for visualization)
