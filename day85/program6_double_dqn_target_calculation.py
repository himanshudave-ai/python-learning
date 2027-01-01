
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Initialize Parameters
np.random.seed(42)

batch_size = 100
state_size = 4
hidden_size = 16
action_size = 3

gamma = 0.99

# STEP 2: Generate Sample Experience Batch
states = np.random.randn(batch_size, state_size)
next_states = np.random.randn(batch_size, state_size)

rewards = np.random.uniform(-1, 5, batch_size)
dones = np.random.choice([0, 1], batch_size, p=[0.8, 0.2])

# STEP 3: Initialize Online Network
W1 = np.random.randn(state_size, hidden_size) * 0.2
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, action_size) * 0.2
b2 = np.zeros((1, action_size))

# STEP 4: Initialize Target Network
target_W1 = W1 + np.random.randn(*W1.shape) * 0.05
target_b1 = b1.copy()

target_W2 = W2 + np.random.randn(*W2.shape) * 0.05
target_b2 = b2.copy()

# STEP 5: Define Q-Value Prediction Function
def predict_q_values(X, w1, b1, w2, b2):
    hidden = np.maximum(0, np.dot(X, w1) + b1)
    return np.dot(hidden, w2) + b2

# STEP 6: Predict Next-State Q-Values
online_next_q = predict_q_values(
    next_states, W1, b1, W2, b2
)

target_next_q = predict_q_values(
    next_states,
    target_W1,
    target_b1,
    target_W2,
    target_b2
)

# STEP 7: Standard DQN Target
standard_targets = (
    rewards
    + gamma * (1 - dones) * np.max(target_next_q, axis=1)
)

# STEP 8: Double DQN Target
# Online Network selects the best action
best_actions = np.argmax(online_next_q, axis=1)

# Target Network evaluates the selected action
selected_target_q = target_next_q[
    np.arange(batch_size),
    best_actions
]

double_dqn_targets = (
    rewards
    + gamma * (1 - dones) * selected_target_q
)

# STEP 9: Calculate Differences
differences = double_dqn_targets - standard_targets

print("STANDARD DQN VS DOUBLE DQN")
print("--------------------------------")

print("Experience Batch Size:", batch_size)
print("Action Space:", action_size)

print(
    "Standard DQN Mean Target:",
    round(np.mean(standard_targets), 4)
)

print(
    "Double DQN Mean Target:",
    round(np.mean(double_dqn_targets), 4)
)

print(
    "Mean Absolute Target Difference:",
    round(np.mean(np.abs(differences)), 4)
)

print("\nSample Standard DQN Targets:")
print(np.round(standard_targets[:10], 3))

print("\nSample Double DQN Targets:")
print(np.round(double_dqn_targets[:10], 3))

print("\nTerminal Transitions:", int(np.sum(dones)))

# STEP 10: Visualize Target Comparison
plt.figure(figsize=(10, 5))

indices = np.arange(30)

plt.plot(
    indices,
    standard_targets[:30],
    marker="o",
    label="Standard DQN"
)

plt.plot(
    indices,
    double_dqn_targets[:30],
    marker="x",
    label="Double DQN"
)

plt.title("Standard DQN vs Double DQN Targets")
plt.xlabel("Experience Sample")
plt.ylabel("Bellman Target")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 11: Visualize Target Differences
plt.figure(figsize=(10, 5))

plt.hist(differences, bins=20, edgecolor="black")

plt.title("Distribution of DQN Target Differences")
plt.xlabel("Double DQN - Standard DQN")
plt.ylabel("Frequency")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDouble DQN Target Calculation Completed Successfully!")
