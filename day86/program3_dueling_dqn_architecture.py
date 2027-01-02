import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# STEP 1: Generate Input States
states = np.random.rand(200, 4)

# STEP 2: Initialize Shared Network
W_shared = np.random.randn(4, 16) * 0.1

hidden = np.maximum(0, states @ W_shared)

# STEP 3: Value Stream
W_value = np.random.randn(16, 1) * 0.1
value = hidden @ W_value

# STEP 4: Advantage Stream
W_advantage = np.random.randn(16, 3) * 0.1
advantage = hidden @ W_advantage

# STEP 5: Combine Value and Advantage
q_values = value + (
    advantage - advantage.mean(axis=1, keepdims=True)
)

# STEP 6: Predict Best Actions
best_actions = np.argmax(q_values, axis=1)

print("DUELING DQN RESULTS")
print("-------------------")
print("Input Shape:", states.shape)
print("Hidden Layer Shape:", hidden.shape)
print("Value Stream Shape:", value.shape)
print("Advantage Stream Shape:", advantage.shape)
print("Q-Value Shape:", q_values.shape)

print("\nSample Q-Values:")
print(np.round(q_values[:5], 4))

print("\nSample Best Actions:")
print(best_actions[:20])

# STEP 7: Visualize Streams
plt.figure(figsize=(10, 5))

plt.plot(value[:50], label="Value Stream")
plt.plot(
    advantage[:50].mean(axis=1),
    label="Mean Advantage Stream"
)

plt.title("Dueling DQN: Value vs Advantage")
plt.xlabel("Sample")
plt.ylabel("Output")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDueling DQN Completed Successfully!")