# Galton Board Simulation

This project simulates a Galton Board (also known as a bean machine), where marbles drop through a triangular grid of pegs and accumulate in capture bins at the bottom, forming an empirical normal distribution.

## Features
- **Physically Authentic Rigid Body Dynamics**: Implements 2D linear and rotational motion, friction-induced spin transfer, and restitution coefficient.
- **O(N) Spatial Optimization**: Uses vertical band filtering for peg collisions and 2D spatial grid hashing for marble-marble interactions.
- **Real-Time Interactive Visualization**: Matplotlib GUI animation displaying marble motion, live bin count histogram, continuous fitted normal curve, and theoretical binomial overlay.
- **Live Statistical Overlay Engine**: Calculates empirical mean ($\mu$), variance ($\sigma^2$), standard deviation ($\sigma$), skewness, and Chi-Square ($\chi^2$) goodness-of-fit test with $p$-value.
- **Headless Mode**: Fast-forward simulation mode for quick batch data collection and statistical reporting.

## Usage

### Interactive Live Animation (Default)
To run the live interactive simulation with graphical display:
```bash
python3 main.py
```

Customize the experiment parameters (e.g., 300 marbles with 10 peg rows):
```bash
python3 main.py --num_rows 10 --num_balls 300
```

### Headless Fast-Forward Mode
To run the physics simulation in fast-forward headless mode without rendering the animation window:
```bash
python3 main.py --no-animation --num_balls 500
```

## Command-Line Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--num_rows` | `int` | `8` | Number of rows of pegs |
| `--num_balls` | `int` | `150` | Total number of marbles to drop |
| `--peg_radius` | `float` | `1.2` | Radius of each peg |
| `--marble_radius` | `float` | `0.8` | Radius of falling marbles |
| `--restitution` | `float` | `0.70` | Coefficient of restitution $e \in [0.65, 0.75]$ |
| `--friction` | `float` | `0.20` | Tangential friction coefficient $\mu$ |
| `--peg_imperfection` | `float` | `0.005` | Peg position micro-imperfection offset fraction |
| `--substeps` | `int` | `12` | Physics substeps per animation frame |
| `--dt` | `float` | `0.01` | Physics substep time step $\Delta t$ |
| `--no-animation` | `flag` | `false` | Run in headless fast-forward mode without live window |

## Physics Engine

### Integration Dynamics (`src/simulation/marble.py`)

The simulation updates linear and rotational state for each marble using **semi-implicit Euler integration** for numerical stability:

```python
self.velocity = self.velocity + acceleration * dt
self.position = self.position + self.velocity * dt
self.angle += self.angular_velocity * dt
self.angular_velocity *= (1.0 - 0.2 * dt)
```

### Collision Resolution & Spatial Hashing (`src/simulation/collisions.py`)

Collisions between marbles, pegs, and walls are resolved via impulse-based dynamics:

1. **Marble-Peg Collisions**: Distance checking with vertical band filtering ($O(N)$ candidate pruning). Resolves overlap positional correction, normal reflection with restitution, and tangential friction torque transfer.
2. **Marble-Wall Collisions**: Point-to-line segment projection, positional separation along wall normals, and impulse response.
3. **Marble-Marble Collisions**: 2D spatial grid hashing to test neighboring cells, resolving mutual mass-weighted separation and linear/rotational impulse exchange.

## Statistical Engine (`src/stats/statistics.py`)

The simulation tracks capture bin counts in real time and computes empirical and theoretical distribution metrics:

- **Empirical Mean ($\mu$)**: $\sum (x_i \cdot c_i) / N$
- **Variance ($\sigma^2$)**: $\sum c_i (x_i - \mu)^2 / N$
- **Standard Deviation ($\sigma$)**: $\sqrt{\sigma^2}$
- **Skewness**: $\sum c_i (x_i - \mu)^3 / (N \cdot \sigma^3)$
- **Theoretical Binomial Distribution**: $B(n, p=0.5)$ where $n = \text{num\_bins} - 1$
- **Chi-Square ($\chi^2$) Goodness-of-Fit Test**: Compares empirical bin counts to expected normal distribution probabilities to return a statistical $p$-value.

## Requirements
- Python 3.x
- NumPy
- Matplotlib
- SciPy (optional, fallback provided for Chi-Square $p$-value)
