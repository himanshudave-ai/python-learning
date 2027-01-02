import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# STEP 1: Environment Configuration
states = 20
actions = 4
episodes = 500

gamma = 0.95
learning_rate = 0.05
tau = 0.05

# STEP 2: Initialize Online and Target Networks
online_weights = np.random.randn(states, actions) * 0.1
target_weights = online_weights.copy()

rewards_history = []
loss_history = []

# STEP 3: Training Simulation
for episode in range(episodes):

    state = np.random.randint(states)

    total_reward = 0
    episode_losses = []

    for step in range(20):

        # Select Action
        q_values = online_weights[state]

        epsilon = max(0.05, 1 - episode / episodes)

        if np.random.rand() < epsilon:
            action = np.random.randint(actions)
        else:
            action = np.argmax(q_values)

        # Environment Transition
        next_state = np.random.randint(states)
        reward = np.random.uniform(0, 10)

        # Target Q-Value
        target = reward + gamma * np.max(
            target_weights[next_state]
        )

        # TD Error
        error = target - online_weights[state, action]

        # Update Online Network
        online_weights[state, action] += (
            learning_rate * error
        )

        episode_losses.append(error ** 2)
        total_reward += reward

        state = next_state

    # STEP 4: Soft Target Update
    target_weights = (
        tau * online_weights
        + (1 - tau) * target_weights
    )

    rewards_history.append(total_reward)
    loss_history.append(np.mean(episode_losses))


# STEP 5: Calculate Moving Average
window = 30

moving_average = np.convolve(
    rewards_history,
    np.ones(window) / window,
    mode="valid"
)

# STEP 6: Display Results
print("ADVANCED DQN PROJECT RESULTS")
print("----------------------------")

print("Total Episodes:", episodes)
print("Number of States:", states)
print("Number of Actions:", actions)
print("Gamma:", gamma)
print("Learning Rate:", learning_rate)
print("Soft Update Tau:", tau)

print(
    "Average Reward:",
    round(np.mean(rewards_history), 4)
)

print(
    "Final 30-Episode Average:",
    round(np.mean(rewards_history[-30:]), 4)
)

print(
    "Final Training Loss:",
    round(loss_history[-1], 6)
)

# STEP 7: Visualize Training Reward
plt.figure(figsize=(10, 5))

plt.plot(
    rewards_history,
    alpha=0.3,
    label="Episode Reward"
)

plt.plot(
    range(window - 1, episodes),
    moving_average,
    label="Moving Average"
)

plt.title("Advanced DQN Training Rewards")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 8: Visualize Training Loss
plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.title("Advanced DQN Training Loss")
plt.xlabel("Episode")
plt.ylabel("Mean Squared TD Error")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nAdvanced DQN Project Completed Successfully!")