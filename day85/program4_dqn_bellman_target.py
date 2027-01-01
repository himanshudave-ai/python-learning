
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Initialize Parameters
np.random.seed(42)

batch_size = 64
gamma = 0.99

# STEP 2: Generate Sample Replay Batch
rewards = np.random.uniform(-2, 10, batch_size)
dones = np.random.choice([0, 1], batch_size, p=[0.8, 0.2])

# Simulated next-state Q-values from target network
next_q_values = np.random.uniform(0, 20, (batch_size, 2))

# STEP 3: Calculate Maximum Next-State Q-Values
max_next_q = np.max(next_q_values, axis=1)

# STEP 4: Calculate Bellman Targets
bellman_targets = rewards + gamma * max_next_q * (1 - dones)

# STEP 5: Generate Current Online Q-Values
current_q_values = np.random.uniform(0, 20, batch_size)

# STEP 6: Calculate TD Errors
td_errors = bellman_targets - current_q_values

# STEP 7: Calculate Loss
mse_loss = np.mean(td_errors ** 2)

# Huber Loss
delta = 1.0

huber_errors = np.where(
    np.abs(td_errors) <= delta,
    0.5 * td_errors ** 2,
    delta * (np.abs(td_errors) - 0.5 * delta)
)

huber_loss = np.mean(huber_errors)

# STEP 8: Display Results
print("DQN BELLMAN TARGET CALCULATION")
print("--------------------------------")
print("Batch Size:", batch_size)
print("Discount Factor:", gamma)
print("Terminal States:", np.sum(dones))
print("Non-Terminal States:", np.sum(1 - dones))

print("\nSample Bellman Targets:")
print(np.round(bellman_targets[:10], 3))

print("\nSample Current Q-Values:")
print(np.round(current_q_values[:10], 3))

print("\nSample TD Errors:")
print(np.round(td_errors[:10], 3))

print("\nMSE Loss:", round(mse_loss, 4))
print("Huber Loss:", round(huber_loss, 4))

# STEP 9: Visualize Bellman Targets
plt.figure(figsize=(10, 5))

plt.plot(
    bellman_targets[:30],
    marker="o",
    label="Bellman Targets"
)

plt.plot(
    current_q_values[:30],
    marker="x",
    label="Current Q-Values"
)

plt.title("DQN Bellman Target vs Current Q-Values")
plt.xlabel("Sample Index")
plt.ylabel("Q-Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 10: Visualize TD Errors
plt.figure(figsize=(10, 5))

plt.hist(td_errors, bins=15, edgecolor="black")
plt.title("Distribution of DQN TD Errors")
plt.xlabel("TD Error")
plt.ylabel("Frequency")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDQN Bellman Target Calculation Completed Successfully!")
