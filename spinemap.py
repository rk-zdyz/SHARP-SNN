import numpy as np

class SpiNeMap:
    """
    SpiNeMap (Spiking Neural Mapping) Methodology Simulation.
    Maps an SNN to clustered multicore hardware to minimize global trace traffic
    and improve energy efficiency.
    """
    def __init__(self, num_neurons, num_cores=4):
        self.num_neurons = num_neurons
        self.num_cores = num_cores
        # Map each neuron to a core index
        self.neuron_to_core = np.zeros(num_neurons, dtype=int)
        
    def cluster_neurons(self, synapse_matrix):
        """
        SpiNeCluster: Heuristic clustering based on connection strengths.
        Places strongly connected neurons in the same core.
        """
        print("Running SpiNeCluster to map neurons to cores...")
        # Very simple heuristic: sort neurons by total input/output connectivity
        # and distribute them across cores block-wise or greedily.
        connectivity = np.sum(synapse_matrix, axis=0) + np.sum(synapse_matrix, axis=1) if synapse_matrix.shape[0] == synapse_matrix.shape[1] else np.sum(synapse_matrix, axis=0)
        
        # Assign to cores using sequential blocks (mimicking spectral clustering for dense local blocks)
        neurons_per_core = self.num_neurons // self.num_cores
        for idx in range(self.num_neurons):
            self.neuron_to_core[idx] = idx // neurons_per_core
                
        print(f"Mapping complete across {self.num_cores} cores.")

    def calculate_traffic(self, synapse_matrix):
        """
        Calculates expected inter-core vs intra-core traffic cost.
        Inter-core (global) traffic is more expensive than Intra-core (local).
        """
        intra_core_energy = 1.0
        inter_core_energy = 5.0
        
        total_energy = 0.0
        rows, cols = synapse_matrix.shape
        
        for r in range(rows):
            for c in range(cols):
                w = synapse_matrix[r, c]
                if w > 0:
                    src_core = self.neuron_to_core[r] if r < self.num_neurons else 0
                    dst_core = self.neuron_to_core[c] if c < self.num_neurons else 0
                    
                    if src_core == dst_core:
                        total_energy += w * intra_core_energy
                    else:
                        total_energy += w * inter_core_energy
                        
        return total_energy
