import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# STEP 1: Define Network Parameters
input_size = 4
output_size = 3
samples = 200

states = np.random.rand(samples, input_size)

# STEP 2: Initialize Mean and Noise Parameters
mu = np.random.randn(input_size, output_size) * 0.1
sigma = np.full((input_size, output_size), 0.2)

# STEP 3: Generate Noisy Weights
def noisy_weights(mu, sigma):
    noise = np.random.randn(*mu.shape)
    return mu + sigma * noise


# STEP 4: Generate Predictions
normal_weights = mu
noisy_predictions = []
normal_predictions = []

for _ in range(100):

    W = noisy_weights(mu, sigma)

    noisy_q = states @ W
    normal_q = states @ normal_weights

    noisy_predictions.append(noisy_q.mean())
    normal_predictions.append(normal_q.mean())


# STEP 5: Display Results
print("NOISY NETWORK RESULTS")
print("---------------------")

print("Input Samples:", samples)
print("Actions:", output_size)

print(
    "Average Normal Output:",
    round(np.mean(normal_predictions), 4)
)

print(
    "Average Noisy Output:",
    round(np.mean(noisy_predictions), 4)
)

print(
    "Noisy Output Variation:",
    round(np.std(noisy_predictions), 4)
)

# STEP 6: Visualize Exploration
plt.figure(figsize=(10, 5))

plt.plot(normal_predictions, label="Normal Network")
plt.plot(noisy_predictions, label="Noisy Network")

plt.title("Noisy Network Exploration")
plt.xlabel("Forward Pass")
plt.ylabel("Average Q-Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nNoisy Network Completed Successfully!")