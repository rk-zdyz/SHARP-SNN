"""
Verification script for SHARP-SNN Approximate Computing features.
Tests all three approximation levels and validates self-healing still works.
"""

import numpy as np
from network import SharpSNN

np.random.seed(42)


def test_level(level, input_data):
    """Run network at a given approximation level and return results."""
    snn = SharpSNN(n_in=10, n_hidden=5, n_out=2, n_backup=2, approx_level=level)
    output = snn.forward(input_data, time_steps=50, learn=True)
    state = snn.get_state()
    return snn, output, state


def test_self_healing(level, input_data):
    """Test that self-healing works at the given approximation level."""
    snn = SharpSNN(n_in=10, n_hidden=5, n_out=2, n_backup=2, approx_level=level)

    # Run normally first
    snn.forward(input_data, time_steps=20, learn=True)

    # Inject a Dead fault
    target = snn.active_neuron_ids[0]
    snn.neurons[target].inject_fault("Dead")

    # Run to trigger healing
    for _ in range(10):
        snn.forward(input_data, time_steps=20, learn=False)

    return snn, target


def test_runtime_switch(input_data):
    """Test switching approximation levels at runtime."""
    snn = SharpSNN(n_in=10, n_hidden=5, n_out=2, n_backup=2, approx_level="full")
    snn.forward(input_data, time_steps=10, learn=True)

    snn.set_approx_level("moderate")
    snn.forward(input_data, time_steps=10, learn=True)

    snn.set_approx_level("aggressive")
    snn.forward(input_data, time_steps=10, learn=True)

    return snn


def test_weight_quantization():
    """Verify weights are properly quantized at reduced precision."""
    for level, expected_precision in [("moderate", 256), ("aggressive", 16)]:
        snn = SharpSNN(n_in=10, n_hidden=5, n_out=2, n_backup=2, approx_level=level)
        weights = snn.input_synapses.weights
        # Check that weights are multiples of 1/precision
        step_size = 1.0 / expected_precision
        remainders = np.mod(weights, step_size)
        # Allow small floating point error
        is_quantized = np.all((remainders < 1e-9) | (np.abs(remainders - step_size) < 1e-9))
        yield level, expected_precision, is_quantized


def main():
    print("=" * 60)
    print("  SHARP-SNN Approximate Computing Verification")
    print("=" * 60)

    input_data = np.random.rand(10) * 0.8
    all_passed = True

    # ─── Test 1: All levels produce valid output ───────────────
    print("\n[Test 1] Valid output at all approximation levels")
    for level in ["full", "moderate", "aggressive"]:
        snn, output, state = test_level(level, input_data)
        has_nan = np.any(np.isnan(output))
        has_inf = np.any(np.isinf(output))
        ok = not has_nan and not has_inf
        status = "PASS" if ok else "FAIL"
        approx = state["approx"]
        print(f"  [{status}] {level:>10s}  |  savings={approx['savings_pct']:5.1f}%  "
              f"|  ops_saved={approx['ops_saved']}  |  valid_output={ok}")
        if not ok:
            all_passed = False

    # ─── Test 2: Savings increase with approximation ───────────
    print("\n[Test 2] Compute savings increase with approximation level")
    savings = {}
    for level in ["full", "moderate", "aggressive"]:
        _, _, state = test_level(level, input_data)
        savings[level] = state["approx"]["savings_pct"]

    increasing = savings["full"] <= savings["moderate"] <= savings["aggressive"]
    status = "PASS" if increasing else "FAIL"
    print(f"  [{status}] full={savings['full']:.1f}% <= moderate={savings['moderate']:.1f}% "
          f"<= aggressive={savings['aggressive']:.1f}%")
    if not increasing:
        all_passed = False

    # ─── Test 3: Weight quantization ──────────────────────────
    print("\n[Test 3] Weight quantization at reduced precision levels")
    for level, precision, is_quantized in test_weight_quantization():
        status = "PASS" if is_quantized else "FAIL"
        print(f"  [{status}] {level:>10s}  |  precision={precision} levels  |  quantized={is_quantized}")
        if not is_quantized:
            all_passed = False

    # ─── Test 4: Self-healing at all levels ───────────────────
    print("\n[Test 4] Self-healing works at all approximation levels")
    for level in ["full", "moderate", "aggressive"]:
        snn, target = test_self_healing(level, input_data)
        healed = len(snn.recovery_engine.log) > 0
        status = "PASS" if healed else "FAIL"
        print(f"  [{status}] {level:>10s}  |  healed={healed}  |  log={snn.recovery_engine.log[:2]}")
        if not healed:
            all_passed = False

    # ─── Test 5: Runtime level switching ──────────────────────
    print("\n[Test 5] Runtime approximation level switching")
    try:
        snn = test_runtime_switch(input_data)
        current_level = snn.approx_config.level
        ok = current_level == "aggressive"
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] Final level after switches: {current_level}")
        if not ok:
            all_passed = False
    except Exception as e:
        print(f"  [FAIL] Exception during runtime switch: {e}")
        all_passed = False

    # ─── Summary ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_passed:
        print("  [OK] ALL TESTS PASSED")
    else:
        print("  [!!] SOME TESTS FAILED")
    print("=" * 60)


if __name__ == "__main__":
    main()
