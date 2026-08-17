"""
SHARP-SNN Simulation Suite
==========================
Runs structured scenarios against the SNN, collects time-series metrics,
and produces a 4-panel matplotlib figure saved as simulation_results.png.

Scenarios
---------
1. Baseline          – healthy network, no faults
2. Dead Neuron       – kill neuron 0 at t=100, watch self-healing
3. Silent Neuron     – inject Silent fault at t=100, observe auto-tuning
4. Cascading Faults  – kill neurons one-by-one until network can't recover
5. Approx Comparison – same input at full / moderate / aggressive levels

Usage
-----
    python simulate.py
"""

import numpy as np
import matplotlib.pyplot as plt
from network import SharpSNN

np.random.seed(42)

# ── Shared constants ────────────────────────────────────────────────
N_IN, N_HIDDEN, N_OUT, N_BACKUP = 10, 5, 2, 2
STEPS_PER_FORWARD = 5          # time_steps per forward() call
INPUT_DATA = np.random.rand(N_IN) * 0.8


# ── Metric collector ───────────────────────────────────────────────
def collect_metrics(snn):
    """Return a dict of scalar metrics for one simulation tick."""
    state = snn.get_state()
    neuron_states = state["neurons"]

    # Spike rate: fraction of active neurons that spiked this step
    active = [n for n in neuron_states if n["is_active"] and not n["is_backup"]]
    spike_rate = np.mean([1.0 if n["potential"] == 0.0 else 0.0 for n in active]) if active else 0.0

    # Mean health
    healths = [n["health"] for n in neuron_states if not n["is_backup"]]
    mean_health = np.mean(healths) if healths else 0.0

    # Energy
    energy = state["energy"]

    # Mean weight
    mean_weight = np.mean(snn.input_synapses.weights)

    # Resilience
    resilience = state["metrics"]["resilience"]

    return {
        "spike_rate": spike_rate,
        "health": mean_health,
        "energy": energy,
        "weight": mean_weight,
        "resilience": resilience,
    }


def run_ticks(snn, n_ticks, learn=True):
    """Run `n_ticks` forward passes, return list of metric dicts."""
    metrics = []
    for _ in range(n_ticks):
        snn.forward(INPUT_DATA, time_steps=STEPS_PER_FORWARD, learn=learn)
        metrics.append(collect_metrics(snn))
    return metrics


# ── Scenario 1: Baseline ───────────────────────────────────────────
def scenario_baseline():
    print("  [1/5] Baseline – healthy network, 300 ticks ...")
    snn = SharpSNN(N_IN, N_HIDDEN, N_OUT, N_BACKUP)
    return run_ticks(snn, 300)


# ── Scenario 2: Dead Neuron Recovery ───────────────────────────────
def scenario_dead_neuron():
    print("  [2/5] Dead Neuron – kill neuron 0 at t=100 ...")
    snn = SharpSNN(N_IN, N_HIDDEN, N_OUT, N_BACKUP)
    metrics = run_ticks(snn, 100, learn=True)

    # Inject Dead fault
    target = snn.active_neuron_ids[0]
    snn.neurons[target].inject_fault("Dead")
    print(f"        → Killed neuron {target}")

    metrics += run_ticks(snn, 200, learn=False)
    return metrics


# ── Scenario 3: Silent Neuron Tuning ───────────────────────────────
def scenario_silent_neuron():
    print("  [3/5] Silent Neuron – inject Silent fault at t=100 ...")
    snn = SharpSNN(N_IN, N_HIDDEN, N_OUT, N_BACKUP)
    metrics = run_ticks(snn, 100, learn=True)

    # Inject Silent fault
    target = snn.active_neuron_ids[0]
    snn.neurons[target].inject_fault("Silent")
    print(f"        → Silenced neuron {target}")

    metrics += run_ticks(snn, 200, learn=True)
    return metrics


# ── Scenario 4: Cascading Failures ─────────────────────────────────
def scenario_cascading():
    print("  [4/5] Cascading Failures – kill one neuron every 100 ticks ...")
    snn = SharpSNN(N_IN, N_HIDDEN, N_OUT, N_BACKUP)
    metrics = run_ticks(snn, 50, learn=True)

    killed = set()  # Track already-killed neurons to avoid re-kill loops
    max_kills = N_HIDDEN + N_BACKUP

    for _ in range(max_kills):
        # Find an active neuron we haven't killed yet
        candidates = [nid for nid in snn.active_neuron_ids if nid not in killed]
        if not candidates:
            break
        target = candidates[0]
        snn.neurons[target].inject_fault("Dead")
        killed.add(target)
        print(f"        → Killed neuron {target} (active remaining: {len(snn.active_neuron_ids)})")
        metrics += run_ticks(snn, 100, learn=False)

    return metrics


# ── Scenario 5: Approximation Level Comparison ─────────────────────
def scenario_approx_comparison():
    print("  [5/5] Approximation Comparison – full / moderate / aggressive ...")
    results = {}

    for level in ["full", "moderate", "aggressive"]:
        snn = SharpSNN(N_IN, N_HIDDEN, N_OUT, N_BACKUP, approx_level=level)
        output = snn.forward(INPUT_DATA, time_steps=50, learn=True)
        state = snn.get_state()
        approx = state["approx"]

        # Use mean output spike rate as a proxy for "accuracy"
        mean_output_rate = np.mean(output)

        results[level] = {
            "output_rate": mean_output_rate,
            "savings_pct": approx["savings_pct"],
            "ops_saved": approx["ops_saved"],
            "total_ops": approx["total_ops"],
        }
        print(f"        {level:>10s}: output_rate={mean_output_rate:.4f}  "
              f"savings={approx['savings_pct']:.1f}%")

    return results


# ── Plotting ────────────────────────────────────────────────────────
def extract(metrics, key):
    return [m[key] for m in metrics]


def smooth(data, window=15):
    """Moving average to remove noise."""
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="same")


def plot_results(baseline, dead, silent, cascade, approx):
    """Generate a clean 4-panel figure and save to simulation_results.png."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("SHARP-SNN  Simulation Results",
                 fontsize=16, fontweight="bold", y=0.98)

    colors = {
        "baseline": "#2196F3",
        "dead":     "#F44336",
        "silent":   "#FF9800",
        "cascade":  "#9C27B0",
    }

    # ── Panel 1: Network Activity (Spike Rate + Energy) ─────────────
    ax = axes[0, 0]
    ax.plot(smooth(extract(baseline, "spike_rate")), label="Baseline", color=colors["baseline"], linewidth=2)
    ax.plot(smooth(extract(dead, "spike_rate")),     label="Dead Fault", color=colors["dead"], linewidth=2)
    ax.plot(smooth(extract(silent, "spike_rate")),   label="Silent Fault", color=colors["silent"], linewidth=2)
    ax.axvline(x=100, color="gray", linestyle="--", alpha=0.6)
    ax.annotate("Fault injected", xy=(100, 0.95), fontsize=8, color="gray", ha="right")
    ax.set_title("Network Activity (Smoothed Spike Rate)")
    ax.set_xlabel("Tick")
    ax.set_ylabel("Mean Spike Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.2)

    # ── Panel 2: Health + Resilience ────────────────────────────────
    ax = axes[0, 1]

    # Health lines (solid)
    ax.plot(extract(baseline, "health"), label="Health: Baseline", color=colors["baseline"], linewidth=2)
    ax.plot(extract(dead, "health"),     label="Health: Dead Fault", color=colors["dead"], linewidth=2)
    ax.plot(extract(silent, "health"),   label="Health: Silent Fault", color=colors["silent"], linewidth=2)

    # Resilience on twin axis (dashed)
    ax2 = ax.twinx()
    resilience = extract(cascade, "resilience")
    ax2.plot(resilience, label="Resilience (Cascading)", color=colors["cascade"],
             linewidth=2.5, linestyle="--")
    ax2.set_ylabel("Resilience", color=colors["cascade"])
    ax2.set_ylim(-0.05, 1.15)
    ax2.tick_params(axis="y", labelcolor=colors["cascade"])

    ax.axvline(x=100, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Neuron Health & Network Resilience")
    ax.set_xlabel("Tick")
    ax.set_ylabel("Mean Health Score")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    ax2.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.2)

    # ── Panel 3: Weight Evolution ───────────────────────────────────
    ax = axes[1, 0]
    ax.plot(extract(baseline, "weight"), label="Baseline", color=colors["baseline"], linewidth=2)
    ax.plot(extract(dead, "weight"),     label="Dead Fault", color=colors["dead"], linewidth=2)
    ax.plot(extract(silent, "weight"),   label="Silent Fault", color=colors["silent"], linewidth=2)
    ax.axvline(x=100, color="gray", linestyle="--", alpha=0.6)
    ax.annotate("Fault injected", xy=(100, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0.75),
                fontsize=8, color="gray", ha="right")
    ax.set_title("Mean Synapse Weight")
    ax.set_xlabel("Tick")
    ax.set_ylabel("Weight")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # ── Panel 4: Approximation Comparison ───────────────────────────
    ax = axes[1, 1]
    levels = list(approx.keys())
    output_rates = [approx[l]["output_rate"] for l in levels]
    savings = [approx[l]["savings_pct"] for l in levels]
    bar_colors = ["#4CAF50", "#FF9800", "#F44336"]
    x = np.arange(len(levels))
    width = 0.32

    ax.bar(x - width / 2, output_rates, width, label="Output Rate", color=bar_colors, alpha=0.85, edgecolor="white")
    ax2 = ax.twinx()
    ax2.bar(x + width / 2, savings, width, label="Savings %", color=bar_colors, alpha=0.35, hatch="//", edgecolor="white")

    ax.set_title("Approximation: Accuracy vs Savings")
    ax.set_xticks(x)
    ax.set_xticklabels([l.capitalize() for l in levels])
    ax.set_ylabel("Mean Output Spike Rate")
    ax2.set_ylabel("Compute Savings (%)")
    ax2.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=9)
    ax2.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = "simulation_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n✓ Figure saved to {out_path}")
    plt.close()


# ── Main ────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  SHARP-SNN  Simulation Suite")
    print("=" * 60)
    print()

    baseline = scenario_baseline()
    dead     = scenario_dead_neuron()
    silent   = scenario_silent_neuron()
    cascade  = scenario_cascading()
    approx   = scenario_approx_comparison()

    print("\nGenerating plots ...")
    plot_results(baseline, dead, silent, cascade, approx)

    print()
    print("=" * 60)
    print("  Simulation complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
