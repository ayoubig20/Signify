"""Statistical analysis tools for model evaluation.

Implements McNemar's test for comparing model pairs, bootstrap confidence
intervals, and statistical significance testing for robust evaluation.
"""

import logging
import numpy as np
from scipy import stats
from typing import Optional

logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """Statistical analysis for sign language recognition evaluation.

    Provides McNemar's test, bootstrap confidence intervals, and
    other statistical tools for rigorous model comparison.

    Args:
        confidence_level: Confidence level for intervals (default 0.95).
        bootstrap_iterations: Number of bootstrap samples (default 1000).
        random_seed: Seed for reproducibility.
    """

    def __init__(
        self,
        confidence_level: float = 0.95,
        bootstrap_iterations: int = 1000,
        random_seed: int = 42,
    ):
        self.confidence_level = confidence_level
        self.bootstrap_iterations = bootstrap_iterations
        self.rng = np.random.RandomState(random_seed)

    def mcnemar_test(
        self,
        predictions_a: list[int],
        predictions_b: list[int],
        targets: list[int],
    ) -> dict:
        """Perform McNemar's test comparing two models.

        Tests whether two models have significantly different error rates
        based on their disagreements on individual samples.

        Args:
            predictions_a: Predictions from model A.
            predictions_b: Predictions from model B.
            targets: Ground truth labels.

        Returns:
            Dictionary with test statistic, p-value, and significance.
        """
        n = len(targets)
        assert len(predictions_a) == n and len(predictions_b) == n

        # Build contingency table
        # b: A correct, B wrong  |  c: A wrong, B correct
        b = 0  # A correct, B incorrect
        c = 0  # A incorrect, B correct

        for i in range(n):
            a_correct = predictions_a[i] == targets[i]
            b_correct = predictions_b[i] == targets[i]
            if a_correct and not b_correct:
                b += 1
            elif not a_correct and b_correct:
                c += 1

        # McNemar's test with continuity correction
        if b + c == 0:
            return {
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "b": b,
                "c": c,
                "note": "No disagreements between models",
            }

        statistic = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1 - stats.chi2.cdf(statistic, df=1)

        alpha = 1 - self.confidence_level
        return {
            "statistic": statistic,
            "p_value": p_value,
            "significant": p_value < alpha,
            "b": b,
            "c": c,
            "favor": "model_a" if b < c else "model_b" if c < b else "neither",
        }

    def bootstrap_confidence_interval(
        self,
        predictions: list[int],
        targets: list[int],
        metric_fn=None,
    ) -> dict:
        """Compute bootstrap confidence interval for accuracy.

        Uses percentile bootstrap method with 1000 iterations by default.

        Args:
            predictions: Model predictions.
            targets: Ground truth labels.
            metric_fn: Optional custom metric function(preds, targets) -> float.
                       Defaults to accuracy.

        Returns:
            Dictionary with mean, CI lower/upper bounds, and std.
        """
        if metric_fn is None:
            metric_fn = lambda p, t: np.mean(np.array(p) == np.array(t)) * 100

        predictions = np.array(predictions)
        targets = np.array(targets)
        n = len(targets)

        scores = []
        for _ in range(self.bootstrap_iterations):
            indices = self.rng.randint(0, n, size=n)
            score = metric_fn(predictions[indices], targets[indices])
            scores.append(score)

        scores = np.array(scores)
        alpha = 1 - self.confidence_level
        lower = np.percentile(scores, 100 * alpha / 2)
        upper = np.percentile(scores, 100 * (1 - alpha / 2))

        return {
            "mean": np.mean(scores),
            "std": np.std(scores),
            "ci_lower": lower,
            "ci_upper": upper,
            "confidence_level": self.confidence_level,
            "n_iterations": self.bootstrap_iterations,
        }

    def paired_t_test(
        self,
        scores_a: list[float],
        scores_b: list[float],
    ) -> dict:
        """Perform paired t-test between two sets of scores.

        Args:
            scores_a: Per-sample or per-fold scores from model A.
            scores_b: Per-sample or per-fold scores from model B.

        Returns:
            Dictionary with t-statistic, p-value, and significance.
        """
        t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
        alpha = 1 - self.confidence_level

        return {
            "t_statistic": t_stat,
            "p_value": p_value,
            "significant": p_value < alpha,
            "mean_diff": np.mean(np.array(scores_a) - np.array(scores_b)),
        }

    def wilcoxon_signed_rank_test(
        self,
        scores_a: list[float],
        scores_b: list[float],
    ) -> dict:
        """Perform Wilcoxon signed-rank test (non-parametric alternative).

        Args:
            scores_a: Scores from model A.
            scores_b: Scores from model B.

        Returns:
            Dictionary with test statistic, p-value, and significance.
        """
        stat, p_value = stats.wilcoxon(scores_a, scores_b)
        alpha = 1 - self.confidence_level

        return {
            "statistic": stat,
            "p_value": p_value,
            "significant": p_value < alpha,
        }

    def comprehensive_comparison(
        self,
        predictions_a: list[int],
        predictions_b: list[int],
        targets: list[int],
        model_a_name: str = "Model A",
        model_b_name: str = "Model B",
    ) -> dict:
        """Run comprehensive statistical comparison between two models.

        Args:
            predictions_a: Predictions from model A.
            predictions_b: Predictions from model B.
            targets: Ground truth labels.
            model_a_name: Display name for model A.
            model_b_name: Display name for model B.

        Returns:
            Comprehensive comparison results.
        """
        acc_a = np.mean(np.array(predictions_a) == np.array(targets)) * 100
        acc_b = np.mean(np.array(predictions_b) == np.array(targets)) * 100

        results = {
            "models": {model_a_name: acc_a, model_b_name: acc_b},
            "accuracy_difference": acc_a - acc_b,
            "mcnemar_test": self.mcnemar_test(
                predictions_a, predictions_b, targets
            ),
            "bootstrap_ci_a": self.bootstrap_confidence_interval(
                predictions_a, targets
            ),
            "bootstrap_ci_b": self.bootstrap_confidence_interval(
                predictions_b, targets
            ),
        }

        # Summary
        mcnemar = results["mcnemar_test"]
        ci_a = results["bootstrap_ci_a"]
        ci_b = results["bootstrap_ci_b"]

        logger.info(
            f"\n{'='*60}\n"
            f"Statistical Comparison: {model_a_name} vs {model_b_name}\n"
            f"{'='*60}\n"
            f"{model_a_name}: {acc_a:.2f}% "
            f"[{ci_a['ci_lower']:.2f}, {ci_a['ci_upper']:.2f}]\n"
            f"{model_b_name}: {acc_b:.2f}% "
            f"[{ci_b['ci_lower']:.2f}, {ci_b['ci_upper']:.2f}]\n"
            f"Difference: {acc_a - acc_b:+.2f}%\n"
            f"McNemar's p-value: {mcnemar['p_value']:.4f} "
            f"({'significant' if mcnemar['significant'] else 'not significant'})\n"
            f"{'='*60}"
        )

        return results
