import math
import numpy as np

try:
    from scipy.stats import chi2
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class GaltonStats(object):
    """Computes real-time empirical and theoretical distribution statistics."""

    def __init__(self, bin_centers: list[float], bin_width: float, num_rows: int):
        self.bin_centers = np.array(bin_centers, dtype=float)
        self.bin_width = float(bin_width)
        self.num_rows = int(num_rows)
        self.num_bins = len(bin_centers)

    def compute(self, bin_counts: list[int] | np.ndarray) -> dict:
        counts = np.array(bin_counts, dtype=float)
        total_N = int(np.sum(counts))

        if total_N == 0:
            return {
                "total_N": 0,
                "mean": 0.0,
                "variance": 0.0,
                "std_dev": 0.0,
                "skewness": 0.0,
                "chi2_stat": 0.0,
                "p_value": 1.0,
                "binomial_counts": np.zeros(self.num_bins),
                "normal_curve_x": np.linspace(self.bin_centers[0] - self.bin_width, self.bin_centers[-1] + self.bin_width, 100),
                "normal_curve_y": np.zeros(100),
            }

        x = self.bin_centers
        mean = float(np.sum(x * counts) / total_N)
        var = float(np.sum(counts * ((x - mean) ** 2)) / total_N)
        std_dev = math.sqrt(max(0.0, var))

        if std_dev > 1e-6:
            skewness = float(np.sum(counts * ((x - mean) ** 3)) / (total_N * (std_dev ** 3)))
        else:
            skewness = 0.0

        # Theoretical Binomial B(n, p=0.5) where n = num_bins - 1
        n_trials = self.num_bins - 1
        binomial_prob = np.array([
            math.comb(n_trials, k) * (0.5 ** n_trials) for k in range(self.num_bins)
        ])
        binomial_counts = total_N * binomial_prob

        # Normal PDF curve over continuous range
        x_plot = np.linspace(
            self.bin_centers[0] - 0.5 * self.bin_width,
            self.bin_centers[-1] + 0.5 * self.bin_width,
            200
        )
        if std_dev > 1e-6:
            norm_pdf = (1.0 / (std_dev * math.sqrt(2 * math.pi))) * np.exp(-0.5 * (((x_plot - mean) / std_dev) ** 2))
            normal_curve_y = norm_pdf * total_N * self.bin_width
        else:
            normal_curve_y = np.zeros_like(x_plot)

        # Expected counts per bin from continuous normal distribution for Chi-Square test
        expected_normal = np.zeros(self.num_bins)
        for i in range(self.num_bins):
            b_left = self.bin_centers[i] - 0.5 * self.bin_width
            b_right = self.bin_centers[i] + 0.5 * self.bin_width
            if std_dev > 1e-6:
                # Integrate normal PDF over bin width
                b_mid = self.bin_centers[i]
                prob = (1.0 / (std_dev * math.sqrt(2 * math.pi))) * math.exp(-0.5 * (((b_mid - mean) / std_dev) ** 2)) * self.bin_width
                expected_normal[i] = total_N * prob
            else:
                expected_normal[i] = total_N / self.num_bins

        # Safeguard expected counts to prevent division by zero
        expected_safe = np.maximum(expected_normal, 1e-3)
        chi2_stat = float(np.sum(((counts - expected_safe) ** 2) / expected_safe))

        # Degrees of freedom: num_bins - 1 (sum constraint) - 2 (mean & var estimated) = num_bins - 3
        df = max(1, self.num_bins - 3)

        if HAS_SCIPY:
            p_value = float(chi2.sf(chi2_stat, df))
        else:
            # Fallback approximation for p-value using Wilson-Hilferty transformation
            z = math.sqrt(2 * chi2_stat) - math.sqrt(2 * df - 1)
            p_value = 0.5 * math.erfc(z / math.sqrt(2))

        return {
            "total_N": total_N,
            "mean": mean,
            "variance": var,
            "std_dev": std_dev,
            "skewness": skewness,
            "chi2_stat": chi2_stat,
            "p_value": max(0.0, min(1.0, p_value)),
            "binomial_counts": binomial_counts,
            "normal_curve_x": x_plot,
            "normal_curve_y": normal_curve_y,
        }
