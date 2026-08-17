import numpy as np
from network import SharpSNN
from spinemap import SpiNeMap
from evolution import EvolutionFramework

def run_all_calculations():
    print("==================================================")
    print(" SHARP-SNN EMPIRICAL CALCULATIONS & METRICS DEMO  ")
    print("==================================================\n")

    # 1. Approximate Computing (AxC) Hardware Savings Calculation
    print("--- 1. Approximate Computing Efficiency ---")
    net_agg = SharpSNN(n_in=10, n_hidden=5, n_out=2, approx_level="aggressive")
    test_data = np.random.rand(10)
    net_agg.forward(test_data, time_steps=50, learn=True)
    
    metrics = net_agg.approx_metrics.get_metrics("aggressive")
    print(f"Total Theoretical Operations: {metrics['total_ops']}")
    print(f"Operations Saved (Skipped):   {metrics['ops_saved']}")
    print(f"-> Computational Savings:     {metrics['savings_pct']}% reduction in MACs\n")

    # 2. SpiNeMap Energy Topology Calculation
    print("--- 2. SpiNeMap Network Traffic Energy ---")
    # Simulate a 100x100 synapse matrix clustered over 4 cores 
    # Create a block-diagonal matrix so there are distinct clusters to map
    mapper = SpiNeMap(num_neurons=100, num_cores=4)
    dummy_synapses = np.zeros((100, 100))
    for i in range(4):
        # Dense connections within core clusters
        dummy_synapses[i*25:(i+1)*25, i*25:(i+1)*25] = np.random.rand(25, 25)
    # Sparse connections between different cores
    dummy_synapses += np.random.rand(100, 100) * 0.1 
    
    # Calculate energy optimally mapped (SpiNeCluster)
    mapper.cluster_neurons(dummy_synapses)
    optimal_energy = mapper.calculate_traffic(dummy_synapses)
    
    # Force worst-case mapping (scrambled randomly across all cores)
    mapper.neuron_to_core = np.random.randint(0, 4, size=100)
    worst_energy = mapper.calculate_traffic(dummy_synapses)
    
    print(f"Worst-Case Mapping Energy: {worst_energy:.2f} pJ")
    print(f"SpiNeCluster Mapped Energy: {optimal_energy:.2f} pJ")
    print(f"-> Inter-core Traffic Energy Reduction: {((worst_energy - optimal_energy)/worst_energy)*100:.1f}%\n")

    # 3. Fault-Tolerance Survival Calculation
    print("--- 3. Evolutionary Robustness Fitness ---")
    ea = EvolutionFramework(population_size=1, generations=1)
    test_net = SharpSNN(n_in=10, n_hidden=5, n_out=2)
    fitness = ea.evaluate_fitness(test_net)
    print(f"Baseline vs Damaged Spike Rate Difference Fitness: {fitness:.2f} / 100.00")
    print("-> (100.0 means the network suffered 0% functionality loss after a neuron died)\n")

if __name__ == "__main__":
    run_all_calculations()
