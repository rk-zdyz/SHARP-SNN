"""
Approximate Computing Metrics for SHARP-SNN.

Tracks operations saved vs total operations to measure the energy-accuracy tradeoff.
"""


class ApproxMetrics:
    """Tracks compute savings from approximate computing techniques."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all counters."""
        self.ops_saved = 0        # Operations skipped due to approximation
        self.total_ops = 0        # Total potential operations
        self.synapse_skips = 0    # Synapse forward computations skipped
        self.stdp_skips = 0       # STDP updates skipped
        self.quantizations = 0    # Number of quantization operations applied

    def record_op(self, total=1, saved=0):
        """Record total operations and how many were saved."""
        self.total_ops += total
        self.ops_saved += saved

    def record_synapse_skip(self, skipped, total):
        """Record synapse skip statistics."""
        self.synapse_skips += skipped
        self.total_ops += total
        self.ops_saved += skipped

    def record_stdp_skip(self, skipped=True):
        """Record an STDP update that was skipped."""
        self.total_ops += 1
        if skipped:
            self.stdp_skips += 1
            self.ops_saved += 1

    def record_quantization(self):
        """Record a quantization operation."""
        self.quantizations += 1

    def compute_savings(self):
        """Returns the percentage of operations saved (0.0 to 1.0)."""
        if self.total_ops == 0:
            return 0.0
        return self.ops_saved / self.total_ops

    def get_metrics(self, approx_level="full"):
        """Returns a dict for the visualizer."""
        return {
            "level": approx_level,
            "savings_pct": round(self.compute_savings() * 100, 1),
            "total_ops": self.total_ops,
            "ops_saved": self.ops_saved,
            "synapse_skips": self.synapse_skips,
            "stdp_skips": self.stdp_skips,
            "quantizations": self.quantizations,
        }
