import numpy as np
import copy
from network import SharpSNN

class EvolutionFramework:
    """
    Evolutionary Framework to breed robustness into SNNs against random faults.
    """
    def __init__(self, population_size=5, generations=3):
        self.population_size = population_size
        self.generations = generations

    def mutate(self, network, mutation_rate=0.1):
        """Randomly alters synaptic weights to explore new structures."""
        # Mutate input synapses
        mask = np.random.rand(*network.input_synapses.weights.shape) < mutation_rate
        noise = np.random.normal(0, 0.1, network.input_synapses.weights.shape)
        network.input_synapses.weights[mask] += noise[mask]
        np.clip(network.input_synapses.weights, 0.0, 1.0, out=network.input_synapses.weights)
        
        # Mutate output synapses
        mask = np.random.rand(*network.output_synapses.weights.shape) < mutation_rate
        noise = np.random.normal(0, 0.1, network.output_synapses.weights.shape)
        network.output_synapses.weights[mask] += noise[mask]
        np.clip(network.output_synapses.weights, 0.0, 1.0, out=network.output_synapses.weights)

    def evaluate_fitness(self, network):
        """
        Fitness = Accuracy - Energy Penalty - Fragility.
        For simulation, we measure how much output spike rate drops when a random hidden neuron dies.
        """
        # Baseline output
        test_input = np.ones(network.n_in) * 0.5
        baseline_spikes = network.forward(test_input, time_steps=20, learn=False)
        baseline_rate = np.sum(baseline_spikes)

        # Inject a fault into a random active neuron
        if len(network.active_neuron_ids) > 0:
            target = np.random.choice(network.active_neuron_ids)
            network.neurons[target].inject_fault("Dead")
            network.active_neuron_ids.remove(target)
            
        # Damaged output
        damaged_spikes = network.forward(test_input, time_steps=20, learn=False)
        damaged_rate = np.sum(damaged_spikes)
        
        # Fitness is higher if damaged rate is close to baseline rate
        # Subtract absolute difference
        fitness = 100 - abs(baseline_rate - damaged_rate)
        return fitness

    def run_evolution(self):
        print(f"Starting Evolution Framework: {self.population_size} networks, {self.generations} generations.")
        
        # Initialize population
        population = [SharpSNN(n_in=10, n_hidden=10, n_out=2) for _ in range(self.population_size)]
        
        for gen in range(self.generations):
            fitness_scores = []
            for i, net in enumerate(population):
                # We need to evaluate a copy because evaluate_fitness damages the network
                net_copy = copy.deepcopy(net)
                score = self.evaluate_fitness(net_copy)
                fitness_scores.append((score, net))
                
            # Sort by descending fitness
            fitness_scores.sort(key=lambda x: x[0], reverse=True)
            print(f"Generation {gen+1} Top Fitness: {fitness_scores[0][0]}")
            
            # Select top performers to breed the next generation
            survivors = [item[1] for item in fitness_scores[:2]]
            
            # Create new population by cloning and mutating survivors
            new_population = []
            while len(new_population) < self.population_size:
                parent = np.random.choice(survivors)
                child = copy.deepcopy(parent)
                self.mutate(child)
                new_population.append(child)
                
            population = new_population
            
        print("Evolution complete. Returning most robust network.")
        return fitness_scores[0][1] # Return the best network
        
if __name__ == "__main__":
    ea = EvolutionFramework(population_size=3, generations=2)
    best_net = ea.run_evolution()
