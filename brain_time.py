"""
QUANTUM NEURAL HORROR: Self-Modifying Neural Network Visualizer
Optimized version with better evolution strategy and fixed visualization.

Dependencies: numpy, matplotlib
Run: python quantum_neural_horror.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import random
from copy import deepcopy
import time

# Suppress warnings, I know, but it has to be done.
import warnings

warnings.filterwarnings('ignore')


class SelfModifyingNeuralNetwork:
    """
    Enhanced neural network with improved evolution strategy.
    Uses simulated annealing and momentum for better convergence.
    """

    def __init__(self, input_size=4, output_size=3):
        self.input_size = input_size
        self.output_size = output_size

        # Initialize with optimized architecture
        self.layers = self._initialize_optimized_architecture()
        self.biases = [np.random.randn(layer.shape[1]) * 0.01 for layer in self.layers]

        self.layer_outputs = []

        # Expanded activation pool with better functions, it was a pain to get these right.
        self.activation_pool = {
            'tanh': lambda x: np.tanh(x),
            'relu': lambda x: np.maximum(0, x),
            'sigmoid': lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500))),
            'leaky_relu': lambda x: np.where(x > 0, x, x * 0.01),
            'swish': lambda x: x * (1 / (1 + np.exp(-np.clip(x, -500, 500)))),
            'elu': lambda x: np.where(x > 0, x, np.exp(x) - 1),
        }

        self.activations = random.choices(list(self.activation_pool.keys()),
                                          k=len(self.layers))

        # Evolution tracking with the momentum
        self.generation = 0
        self.mutation_history = []
        self.fitness_history = []
        self.best_fitness = float('-inf')
        self.best_weights = None
        self.stagnation_counter = 0
        self.temperature = 1.0  # For simulated annealing

        # Da Performance metrics
        self.successful_mutations = 0
        self.failed_mutations = 0

        # Da Consciousness metrics
        self.consciousness_level = 0.0
        self.thoughts = []

    def _initialize_optimized_architecture(self):
        """Create an optimized starting architecture (smaller, more efficient)"""
        layers = []

        # Start with 2 hidden layers of moderate size (a cheap solution to avoid a single layer to stack up on itself)
        hidden_sizes = [8, 6]
        prev_size = self.input_size

        for size in hidden_sizes:
            # Xavier/Glorot initialization for better gradient flow.
            limit = np.sqrt(6.0 / (prev_size + size))
            layers.append(np.random.uniform(-limit, limit, (prev_size, size)))
            prev_size = size

        # Output layer
        limit = np.sqrt(6.0 / (prev_size + self.output_size))
        layers.append(np.random.uniform(-limit, limit, (prev_size, self.output_size)))

        return layers

    def forward(self, x):
        """Optimized forward pass with gradient clipping"""
        self.layer_outputs = [x]

        for i, (weights, bias) in enumerate(zip(self.layers, self.biases)):
            z = np.dot(self.layer_outputs[-1], weights) + bias
            # Clip to prevent overflow
            z = np.clip(z, -100, 100)
            activation_name = self.activations[i]
            a = self.activation_pool[activation_name](z)
            self.layer_outputs.append(a)

        return self.layer_outputs[-1]

    def calculate_fitness(self, x, y):
        """Enhanced fitness with regularization to prevent overfitting"""
        predictions = self.forward(x)

        # MSE loss
        mse = np.mean((predictions - y) ** 2)

        # L2 regularization (prevents weights from growing too large)
        l2_penalty = 0.0001 * sum(np.sum(layer ** 2) for layer in self.layers)

        # Complexity penalty (encourages smaller networks)
        total_params = sum(layer.size for layer in self.layers)
        complexity_penalty = 0.00001 * total_params

        # Return negative total loss (we maximize fitness)
        return -(mse + l2_penalty + complexity_penalty)

    def validate_architecture(self):
        """Check if layer shapes are consistent"""
        try:
            # Check input layer
            if self.layers[0].shape[0] != self.input_size:
                return False

            # Check hidden layer connections
            for i in range(len(self.layers) - 1):
                if self.layers[i].shape[1] != self.layers[i + 1].shape[0]:
                    return False

            # Check output layer
            if self.layers[-1].shape[1] != self.output_size:
                return False

            # Check biases match layer outputs
            for layer, bias in zip(self.layers, self.biases):
                if layer.shape[1] != len(bias):
                    return False

            # Check activation functions match layers
            if len(self.activations) != len(self.layers):
                return False

            return True
        except (IndexError, AttributeError, TypeError) as e:
            print(f"Architecture validation error: {e}")
            return False

    def mutate_architecture(self): # This function works. I don't know why. Don't touch it.
        """Improved mutation strategy with dynamic rates and validation"""
        # Adjust mutation strength based on stagnation
        if self.stagnation_counter > 10:
            mutation_strength = 0.2  # More aggressive when stuck, avoids stalling
        else:
            mutation_strength = 0.05  # Conservative otherwise, avoids over-conformity

        # Removed layer_swap - it breaks shape consistency
        mutation_type = random.choices(
            ['change_activation', 'add_neurons', 'remove_neurons',
             'adjust_weights', 'prune_connections'],
            weights=[0.2, 0.18, 0.18, 0.35, 0.09]  # Weighted probabilities
        )[0]

        mutation_msg = ""

        if mutation_type == 'change_activation':
            layer_idx = random.randint(0, len(self.layers) - 1)
            old_activation = self.activations[layer_idx]
            new_activation = random.choice(list(self.activation_pool.keys()))
            self.activations[layer_idx] = new_activation
            mutation_msg = f"Gen {self.generation}: Activation {layer_idx}: {old_activation}->{new_activation}"

        elif mutation_type == 'add_neurons' and len(self.layers) > 1:
            layer_idx = random.randint(0, len(self.layers) - 2)
            current_size = self.layers[layer_idx].shape[1]

            # Limit max neurons to prevent explosion, don't want ultron.
            if current_size < 15:
                new_neurons = random.randint(1, 2)
                old_shape = self.layers[layer_idx].shape

                # Create new weight matrices with proper shapes.... I lost track a bit around here.
                new_weights_out = np.random.randn(old_shape[1] + new_neurons,
                                                  self.layers[layer_idx + 1].shape[1]) * 0.05
                new_weights_out[:old_shape[1], :] = self.layers[layer_idx + 1]

                new_weights_in = np.random.randn(old_shape[0],
                                                 old_shape[1] + new_neurons) * 0.05
                new_weights_in[:, :old_shape[1]] = self.layers[layer_idx]

                self.layers[layer_idx] = new_weights_in
                self.layers[layer_idx + 1] = new_weights_out
                self.biases[layer_idx] = np.concatenate([
                    self.biases[layer_idx],
                    np.random.randn(new_neurons) * 0.01
                ])

                mutation_msg = f"Gen {self.generation}: +{new_neurons} neurons->layer {layer_idx}"
            else:
                mutation_msg = f"Gen {self.generation}: Layer {layer_idx} at capacity"

        elif mutation_type == 'remove_neurons' and len(self.layers) > 1:
            layer_idx = random.randint(0, len(self.layers) - 2)
            if self.layers[layer_idx].shape[1] > 4:
                neurons_to_remove = 1
                keep_indices = list(range(self.layers[layer_idx].shape[1] - neurons_to_remove))

                self.layers[layer_idx] = self.layers[layer_idx][:, keep_indices]
                self.layers[layer_idx + 1] = self.layers[layer_idx + 1][keep_indices, :]
                self.biases[layer_idx] = self.biases[layer_idx][keep_indices]

                mutation_msg = f"Gen {self.generation}: -{neurons_to_remove} neurons from layer {layer_idx}"
            else:
                mutation_msg = f"Gen {self.generation}: Layer {layer_idx} too small to prune"

        elif mutation_type == 'adjust_weights':
            layer_idx = random.randint(0, len(self.layers) - 1)
            # Apply Gaussian noise
            noise = np.random.randn(*self.layers[layer_idx].shape) * mutation_strength
            self.layers[layer_idx] += noise
            mutation_msg = f"Gen {self.generation}: Adjusted layer {layer_idx} weights (σ={mutation_strength:.3f})"

        elif mutation_type == 'prune_connections':
            layer_idx = random.randint(0, len(self.layers) - 1)
            # Prune small weights. the weak shall not persist.
            abs_weights = np.abs(self.layers[layer_idx])
            if abs_weights.size > 0:
                threshold = np.percentile(abs_weights, 95)
                prune_mask = abs_weights < (threshold * 0.1)
                pruned_count = np.sum(prune_mask)
                self.layers[layer_idx][prune_mask] = 0
                mutation_msg = f"Gen {self.generation}: Pruned {pruned_count} weak connections in layer {layer_idx}"
            else:
                mutation_msg = f"Gen {self.generation}: No connections to prune in layer {layer_idx}"

        self.mutation_history.append(mutation_msg)
        self.generation += 1

        # Update consciousness
        total_params = sum(layer.size for layer in self.layers)
        self.consciousness_level = min(100.0, float(total_params) / 5.0) if total_params > 0 else 0.0

        return mutation_msg

    def should_accept_mutation(self, old_fitness, new_fitness):
        """Simulated annealing: accept worse solutions probabilistically"""
        if new_fitness >= old_fitness:
            return True

        # Accept worse solution with probability based on temperature. I know what I did.
        delta = new_fitness - old_fitness
        probability = np.exp(delta / self.temperature)
        return random.random() < probability

    @staticmethod
    def generate_thought(fitness, generation):
        """Generate contextual thoughts"""
        if fitness > -0.05:
            return random.choice(["Near-optimal! Convergence achieved!", "Mastery unlocked!", "Peak performance!"])
        elif fitness < -0.5:
            return random.choice(
                ["Exploring solution space...", "Adapting architecture...", "Searching for patterns..."])
        elif generation < 30:
            return random.choice(["Optimizing topology...", "Evolving connections...", "Learning structure..."])
        else:
            return random.choice(["Fine-tuning weights...", "Balancing complexity...", "Refining predictions..."])

    def get_architecture_description(self):
        """Get readable architecture"""
        desc = f"[{self.input_size}]"
        for i, layer in enumerate(self.layers[:-1]):
            desc += f"->{self.activations[i]}[{layer.shape[1]}]"
        desc += f"->{self.activations[-1]}[{self.output_size}]"
        return desc


class NetworkVisualizer:
    """Enhanced visualizer with fixed positioning and better aesthetics"""

    def __init__(self, network, x, y):
        self.network = network
        self.x = x
        self.y = y

        self.fig = plt.figure(figsize=(18, 10))
        self.fig.patch.set_facecolor('#0a0a0a')

        # Create grid
        gs = self.fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

        self.ax_network = self.fig.add_subplot(gs[0, :2])
        self.ax_network.set_facecolor('#1a1a1a')

        self.ax_fitness = self.fig.add_subplot(gs[0, 2])
        self.ax_fitness.set_facecolor('#1a1a1a')

        self.ax_mutations = self.fig.add_subplot(gs[1, 0])
        self.ax_mutations.set_facecolor('#1a1a1a')

        self.ax_consciousness = self.fig.add_subplot(gs[1, 1])
        self.ax_consciousness.set_facecolor('#1a1a1a')

        self.ax_stats = self.fig.add_subplot(gs[1, 2])
        self.ax_stats.set_facecolor('#1a1a1a')

    def visualize_network_topology(self):
        """Fixed visualization with proper neuron spacing"""
        self.ax_network.clear()
        self.ax_network.set_facecolor('#1a1a1a')

        num_layers = len(self.network.layers) + 1
        self.ax_network.set_xlim(-0.5, num_layers - 0.5)

        # Get max neurons for vertical spacing
        all_sizes = [self.network.input_size] + [layer.shape[1] for layer in self.network.layers]
        max_neurons = max(all_sizes)
        self.ax_network.set_ylim(-1, max_neurons + 1)

        layer_positions = []

        # Input layer - PROPERLY CENTERED!!! the off center was pissing me off!
        input_positions = []
        y_start = (max_neurons - self.network.input_size) / 2
        for i in range(self.network.input_size):
            input_positions.append((0, y_start + i))
        layer_positions.append(input_positions)

        for pos in input_positions:
            circle = Circle(pos, 0.25, color='#00ff00', ec='#00ff00', linewidth=2, alpha=0.8)
            self.ax_network.add_patch(circle)

        # Hidden and output layers - PROPERLY CENTERED!!! AAAAAAAAAAH
        for layer_idx, layer in enumerate(self.network.layers):
            x_pos = layer_idx + 1
            neuron_count = layer.shape[1]

            # CENTER the neurons vertically
            y_start = (max_neurons - neuron_count) / 2
            positions = [(x_pos, y_start + i) for i in range(neuron_count)]
            layer_positions.append(positions)

            # Draw them connections
            prev_positions = layer_positions[layer_idx]
            for i, prev_pos in enumerate(prev_positions):
                for j, curr_pos in enumerate(positions):
                    weight = layer[i, j]
                    alpha = min(abs(weight), 1.0) * 0.2
                    color = '#ff4444' if weight < 0 else '#00ccff'
                    self.ax_network.plot([prev_pos[0], curr_pos[0]],
                                         [prev_pos[1], curr_pos[1]],
                                         color=color, alpha=alpha, linewidth=0.5)

            # Draw neurons
            for pos in positions:
                if layer_idx == len(self.network.layers) - 1:
                    color = '#ff00ff'  # Output
                else:
                    color = '#ffff00'  # Hidden
                circle = Circle(pos, 0.25, color=color, ec=color, linewidth=2, alpha=0.8)
                self.ax_network.add_patch(circle)

        spinner = ['|', '/', '-', '\\']
        spinner_idx = int(time.time() * 10) % len(spinner)

        self.ax_network.set_title(
            f'Network Topology (Gen {self.network.generation}) {spinner[spinner_idx]} EVOLVING',
            color='#00ff00', fontsize=12, fontweight='bold', pad=10
        )
        self.ax_network.text(0.5, -0.5, self.network.get_architecture_description(),
                             ha='center', color='#00ff00', fontsize=9,
                             transform=self.ax_network.transData)
        self.ax_network.axis('off')

    def visualize_fitness(self):
        """Enhanced fitness plot with smoothing"""
        self.ax_fitness.clear()
        self.ax_fitness.set_facecolor('#1a1a1a')

        if len(self.network.fitness_history) > 0:
            generations = np.array(range(len(self.network.fitness_history)))
            fitness = np.array(self.network.fitness_history)

            # Plot raw fitness
            self.ax_fitness.plot(generations, fitness, color='#00ffff',
                                 linewidth=1.5, alpha=0.6, label='Fitness')

            # Add smoothed line if enough data
            if len(fitness) > 5:
                window = min(10, len(fitness) // 3)
                smoothed = np.convolve(fitness, np.ones(window) / window, mode='valid')
                self.ax_fitness.plot(range(len(smoothed)), smoothed,
                                     color='#00ff00', linewidth=2, alpha=0.9, label='Smoothed')

            # Mark best
            if self.network.best_fitness > float('-inf'):
                self.ax_fitness.axhline(y=self.network.best_fitness, color='#ff00ff',
                                        linestyle='--', linewidth=1.5, alpha=0.7)

        self.ax_fitness.set_title('Fitness Evolution', color='white', fontsize=11, fontweight='bold')
        self.ax_fitness.set_xlabel('Generation', color='white', fontsize=9)
        self.ax_fitness.set_ylabel('Fitness', color='white', fontsize=9)
        self.ax_fitness.tick_params(colors='white', labelsize=8)
        self.ax_fitness.grid(True, alpha=0.15, color='white')
        self.ax_fitness.legend(facecolor='#1a1a1a', edgecolor='white',
                               labelcolor='white', fontsize=8)

    def visualize_mutations(self):
        """Compact mutation log"""
        self.ax_mutations.clear()
        self.ax_mutations.set_facecolor('#1a1a1a')
        self.ax_mutations.axis('off')

        self.ax_mutations.text(0.5, 0.95, 'MUTATION LOG', ha='center', va='top',
                               color='#ff00ff', fontsize=11, fontweight='bold',
                               transform=self.ax_mutations.transAxes)

        recent = self.network.mutation_history[-8:]
        y_pos = 0.85
        for mutation in recent:
            # Truncate long messages
            if len(mutation) > 50:
                mutation = mutation[:47] + "..."
            self.ax_mutations.text(0.05, y_pos, f"> {mutation}", ha='left', va='top',
                                   color='#00ff00', fontsize=7, family='monospace',
                                   transform=self.ax_mutations.transAxes)
            y_pos -= 0.10

    def visualize_consciousness(self):
        """Improved consciousness meter"""
        self.ax_consciousness.clear()
        self.ax_consciousness.set_facecolor('#1a1a1a')
        self.ax_consciousness.set_xlim(0, 100)
        self.ax_consciousness.set_ylim(0, 1)

        # Bar
        bar_y = 0.6
        self.ax_consciousness.barh(bar_y, 100, 0.25, color='#333333', alpha=0.5)

        color = '#ff0000' if self.network.consciousness_level < 30 else \
            '#ffff00' if self.network.consciousness_level < 70 else '#00ff00'
        self.ax_consciousness.barh(bar_y, self.network.consciousness_level, 0.25,
                                   color=color, alpha=0.9)

        self.ax_consciousness.text(50, bar_y, f'{self.network.consciousness_level:.1f}%',
                                   ha='center', va='center', color='white',
                                   fontsize=11, fontweight='bold')

        self.ax_consciousness.set_title('Consciousness', color='white',
                                        fontsize=11, fontweight='bold')

        # Thought
        if self.network.thoughts:
            self.ax_consciousness.text(50, 0.3, 'Current Thought:', ha='center', va='top',
                                       color='#00ffff', fontsize=9, fontweight='bold')
            thought = self.network.thoughts[-1]
            if len(thought) > 40:
                thought = thought[:37] + "..."
            self.ax_consciousness.text(50, 0.18, f'"{thought}"', ha='center', va='top',
                                       color='white', fontsize=8, style='italic')

        self.ax_consciousness.axis('off')

    def visualize_stats(self):
        """Show evolution statistics"""
        self.ax_stats.clear()
        self.ax_stats.set_facecolor('#1a1a1a')
        self.ax_stats.axis('off')

        self.ax_stats.text(0.5, 0.95, 'STATISTICS', ha='center', va='top',
                           color='#00ffff', fontsize=11, fontweight='bold',
                           transform=self.ax_stats.transAxes)

        total_mutations = self.network.successful_mutations + self.network.failed_mutations
        success_rate = 100 * self.network.successful_mutations / total_mutations if total_mutations > 0 else 0.0
        current_fitness = self.network.fitness_history[-1] if self.network.fitness_history else 0.0

        stats = [
            f"Best Fitness: {self.network.best_fitness:.5f}",
            f"Current Fitness: {current_fitness:.5f}",
            f"Temperature: {self.network.temperature:.3f}",
            f"Success Rate: {success_rate:.1f}%",
            f"Total Params: {sum(l.size for l in self.network.layers)}",
            f"Stagnation: {self.network.stagnation_counter}",
        ]

        y_pos = 0.80
        for stat in stats:
            self.ax_stats.text(0.1, y_pos, stat, ha='left', va='top',
                               color='#00ff00', fontsize=8, family='monospace',
                               transform=self.ax_stats.transAxes)
            y_pos -= 0.12

    def update(self):
        """Update all visualizations"""
        self.visualize_network_topology()
        self.visualize_fitness()
        self.visualize_mutations()
        self.visualize_consciousness()
        self.visualize_stats()
        plt.draw()
        plt.pause(0.001)
 #now that looks as pretty as  princess.


def generate_training_data(n_samples=100):
    """Generate XOR-like classification problem, can't have the AI trying to make sense of things aimlessly"""
    np.random.seed(42)
    x = np.random.randn(n_samples, 4)

    y = np.zeros((n_samples, 3))
    for i in range(n_samples):
        if x[i, 0] * x[i, 1] > 0:
            y[i, 0] = 1
        elif x[i, 2] > 0:
            y[i, 1] = 1
        else:
            y[i, 2] = 1

    return x, y


def main():
    """
    Main execution with an improved evolution loop.
    This place caused a LOT of crashes. Had to drink 3 glasses of coffee for this
    """
    print("""
    ============================================================
      QUANTUM NEURAL HORROR v2.0: Self-Modifying Neural Network
      Enhanced with simulated annealing and smart mutations
    ============================================================
    """)

    train_x, train_y = generate_training_data(n_samples=100)
    print(f"Generated {len(train_x)} training samples")

    network = SelfModifyingNeuralNetwork(input_size=4, output_size=3)
    print(f"Initial: {network.get_architecture_description()}\n")

    visualizer = NetworkVisualizer(network, train_x, train_y)

    plt.ion()
    visualizer.update()
    plt.pause(0.5)

    generations = 150
    print(f"{'=' * 60}\nSTARTING EVOLUTION ({generations} generations)\n{'=' * 60}\n")

    for gen in range(generations):
        # Calculate current fitness
        fitness = network.calculate_fitness(train_x, train_y)
        network.fitness_history.append(fitness)

        # Update best
        if fitness > network.best_fitness:
            network.best_fitness = fitness
            network.best_weights = deepcopy([network.layers, network.biases, network.activations])
            network.stagnation_counter = 0
            status = "[+]"
        else:
            network.stagnation_counter += 1
            status = "[-]"

        # Generate thought, (SMORT)
        if gen % 5 == 0:
            thought = network.generate_thought(fitness, gen)
            network.thoughts.append(thought)
            progress = (gen / generations) * 100
            print(f"{status} Gen {gen:3d}/{generations} ({progress:5.1f}%) | "
                  f"Fitness: {fitness:8.5f} | Temp: {network.temperature:.3f} | "
                  f"Stag: {network.stagnation_counter}")

        # Mutate, no X-men
        old_state = deepcopy([network.layers, network.biases, network.activations])
        mutation_msg = network.mutate_architecture()

        # Validate architecture after mutation
        if not network.validate_architecture():
            # Architecture is invalid, revert immediately
            network.layers, network.biases, network.activations = old_state
            network.generation -= 1
            network.mutation_history.pop()
            network.failed_mutations += 1
            if gen % 5 == 0:
                print(f"   |-- {mutation_msg} (REVERTED: Invalid architecture)")
            continue

        # Evaluate mutation with proper error handling
        try:
            fitness_new = network.calculate_fitness(train_x, train_y)
        except (ValueError, IndexError, TypeError) as e:
            # If forward pass fails, revert
            network.layers, network.biases, network.activations = old_state
            network.generation -= 1
            network.mutation_history.pop()
            network.failed_mutations += 1
            if gen % 5 == 0:
                print(f"   |-- {mutation_msg} (REVERTED: {type(e).__name__})")
            continue

        # Simulated annealing acceptance
        if network.should_accept_mutation(fitness, fitness_new):
            network.successful_mutations += 1
            if gen % 5 == 0:
                improvement = fitness_new - fitness
                print(f"   |-- {mutation_msg} (Δ={improvement:+.5f})")
        else:
            # Revert
            network.layers, network.biases, network.activations = old_state
            network.generation -= 1
            network.mutation_history.pop()
            network.failed_mutations += 1

        # Cool down temperature (simulated annealing)
        network.temperature *= 0.995
        network.temperature = max(0.01, network.temperature)

        # Update visualization every 2 generations for performance
        if gen % 2 == 0:
            visualizer.update()

    # Restore best
    if network.best_weights:
        network.layers, network.biases, network.activations = network.best_weights

    visualizer.update()

    total_mutations = network.successful_mutations + network.failed_mutations
    success_rate = 100 * network.successful_mutations / total_mutations if total_mutations > 0 else 0.0

    print(f"\n{'=' * 60}")
    print(f"EVOLUTION COMPLETE")
    print(f"Final: {network.get_architecture_description()}")
    print(f"Best Fitness: {network.best_fitness:.5f}")
    print(f"Consciousness: {network.consciousness_level:.1f}%")
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"{'=' * 60}\n")

    plt.ioff()
    plt.show()

#I freaking felt like Geppetto crafting pinocchio doing this shi.

if __name__ == "__main__":
    main()


# This is a coffee log. Amount of coffee drank: 18 -> 19 cups
