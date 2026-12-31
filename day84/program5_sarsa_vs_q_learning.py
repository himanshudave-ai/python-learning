
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Define Environment
states = 7
actions = 2
episodes = 500
max_steps = 30

def environment(state, action):

    if action == 1:
        next_state = min(state + 1, states - 1)
    else:
        next_state = max(state - 1, 0)

    if next_state == states - 1:
        reward = 100
        done = True
    else:
        reward = -1
        done = False

    return next_state, reward, done


# STEP 2: Epsilon-Greedy Action Selection
def choose_action(q_table, state, epsilon):

    if np.random.random() < epsilon:
        return np.random.randint(actions)

    return np.argmax(q_table[state])


# STEP 3: Q-Learning Algorithm
def train_q_learning():

    q_table = np.zeros((states, actions))
    reward_history = []

    alpha = 0.2
    gamma = 0.9
    epsilon = 0.3

    for episode in range(episodes):

        state = 0
        total_reward = 0

        for step in range(max_steps):

            action = choose_action(
                q_table, state, epsilon
            )

            next_state, reward, done = environment(
                state, action
            )

            old_value = q_table[state, action]

            if done:
                next_max = 0
            else:
                next_max = np.max(q_table[next_state])

            target = reward + gamma * next_max

            q_table[state, action] = old_value + alpha * (
                target - old_value
            )

            total_reward += reward
            state = next_state

            if done:
                break

        reward_history.append(total_reward)
        epsilon = max(0.02, epsilon * 0.995)

    return q_table, reward_history


# STEP 4: SARSA Algorithm
def train_sarsa():

    q_table = np.zeros((states, actions))
    reward_history = []

    alpha = 0.2
    gamma = 0.9
    epsilon = 0.3

    for episode in range(episodes):

        state = 0

        action = choose_action(
            q_table, state, epsilon
        )

        total_reward = 0

        for step in range(max_steps):

            next_state, reward, done = environment(
                state, action
            )

            if done:
                target = reward

            else:
                next_action = choose_action(
                    q_table, next_state, epsilon
                )

                target = reward + gamma * q_table[
                    next_state, next_action
                ]

            old_value = q_table[state, action]

            q_table[state, action] = old_value + alpha * (
                target - old_value
            )

            total_reward += reward

            if done:
                break

            state = next_state
            action = next_action

        reward_history.append(total_reward)
        epsilon = max(0.02, epsilon * 0.995)

    return q_table, reward_history


# STEP 5: Train Both Algorithms
q_table_q, q_rewards = train_q_learning()
q_table_sarsa, sarsa_rewards = train_sarsa()


# STEP 6: Calculate Moving Averages
def moving_average(values, window=30):

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


q_average = moving_average(q_rewards)
sarsa_average = moving_average(sarsa_rewards)


# STEP 7: Display Results
print("SARSA VS Q-LEARNING COMPARISON")
print("--------------------------------")

print("Total Episodes:", episodes)

print("\nQ-LEARNING")
print("Average Reward:", round(np.mean(q_rewards), 2))
print("Final 50 Episode Reward:",
      round(np.mean(q_rewards[-50:]), 2))

print("\nSARSA")
print("Average Reward:", round(np.mean(sarsa_rewards), 2))
print("Final 50 Episode Reward:",
      round(np.mean(sarsa_rewards[-50:]), 2))


# STEP 8: Visualize Learning Performance
plt.figure(figsize=(11, 6))

plt.plot(
    q_average,
    label="Q-Learning",
    linewidth=2
)

plt.plot(
    sarsa_average,
    label="SARSA",
    linewidth=2
)

plt.title("SARSA vs Q-Learning Training Performance")
plt.xlabel("Episode")
plt.ylabel("30-Episode Moving Average Reward")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# STEP 9: Compare Learned Q-Tables
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, table, title in [
    (axes[0], q_table_q, "Q-Learning Q-Table"),
    (axes[1], q_table_sarsa, "SARSA Q-Table")
]:

    image = ax.imshow(table, cmap="viridis", aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Action")
    ax.set_ylabel("State")

    for i in range(states):
        for j in range(actions):
            ax.text(
                j, i,
                f"{table[i, j]:.1f}",
                ha="center",
                va="center",
                color="white"
            )

    fig.colorbar(image, ax=ax)

plt.tight_layout()
plt.show()

print("\nSARSA vs Q-Learning Completed Successfully!")
