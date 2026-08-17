"""
Approximate Computing Configuration for SHARP-SNN.

Controls the precision-efficiency tradeoff across the entire SNN pipeline.
Three preset levels: 'full' (exact), 'moderate', and 'aggressive'.
"""


class ApproxConfig:
    """Centralized configuration for all approximation knobs."""

    # Preset configurations: (weight_precision, encoding_jitter, synapse_skip, stdp_interval, potential_levels)
    PRESETS = {
        "full": {
            "weight_precision": 0,       # 0 = no quantization (full 32-bit float)
            "encoding_jitter": 0.0,      # No noise added during encoding
            "synapse_skip": 0.0,         # No synapses skipped
            "stdp_interval": 1,          # STDP every step
            "potential_levels": 0,       # 0 = no quantization
        },
        "moderate": {
            "weight_precision": 256,     # 8-bit equivalent (256 discrete levels)
            "encoding_jitter": 0.05,     # ±5% noise on input encoding
            "synapse_skip": 0.1,         # Skip 10% of synapse computations
            "stdp_interval": 2,          # STDP every 2nd step
            "potential_levels": 16,      # 16 discrete voltage levels
        },
        "aggressive": {
            "weight_precision": 16,      # 4-bit equivalent (16 discrete levels)
            "encoding_jitter": 0.15,     # ±15% noise on input encoding
            "synapse_skip": 0.3,         # Skip 30% of synapse computations
            "stdp_interval": 5,          # STDP every 5th step
            "potential_levels": 8,       # 8 discrete voltage levels
        },
    }

    def __init__(self, level="full"):
        if level not in self.PRESETS:
            raise ValueError(f"Unknown approximation level '{level}'. Choose from: {list(self.PRESETS.keys())}")
        
        self.level = level
        preset = self.PRESETS[level]
        
        self.weight_precision = preset["weight_precision"]
        self.encoding_jitter = preset["encoding_jitter"]
        self.synapse_skip = preset["synapse_skip"]
        self.stdp_interval = preset["stdp_interval"]
        self.potential_levels = preset["potential_levels"]

    def set_level(self, level):
        """Change approximation level at runtime."""
        if level not in self.PRESETS:
            raise ValueError(f"Unknown approximation level '{level}'. Choose from: {list(self.PRESETS.keys())}")
        
        self.level = level
        preset = self.PRESETS[level]
        
        self.weight_precision = preset["weight_precision"]
        self.encoding_jitter = preset["encoding_jitter"]
        self.synapse_skip = preset["synapse_skip"]
        self.stdp_interval = preset["stdp_interval"]
        self.potential_levels = preset["potential_levels"]

    def __repr__(self):
        return (f"ApproxConfig(level='{self.level}', weight_precision={self.weight_precision}, "
                f"encoding_jitter={self.encoding_jitter}, synapse_skip={self.synapse_skip}, "
                f"stdp_interval={self.stdp_interval}, potential_levels={self.potential_levels})")
