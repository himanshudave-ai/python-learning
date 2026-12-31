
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


# STEP 3: Train Double Q-Learning
def train_double_q_learning():

    q1 = np.zeros((states, actions))
    q2 = np.zeros((states, actions))

    alpha = 0.2
    gamma = 0.9
    epsilon = 0.3

    reward_history = []

    for episode in range(episodes):

        state = 0
        total_reward = 0

        for step in range(max_steps):

            combined_q = q1 + q2

            action = choose_action(
                combined_q, state, epsilon
            )

            next_state, reward, done = environment(
                state, action
            )

            if np.random.random() < 0.5:

                if done:
                    target = reward
                else:
                    best_action = np.argmax(q1[next_state])

                    target = reward + gamma * q2[
                        next_state, best_action
                    ]

                q1[state, action] += alpha * (
                    target - q1[state, action]
                )

            else:

                if done:
                    target = reward
                else:
                    best_action = np.argmax(q2[next_state])

                    target = reward + gamma * q1[
                        next_state, best_action
                    ]

                q2[state, action] += alpha * (
                    target - q2[state, action]
                )

            total_reward += reward
            state = next_state

            if done:
                break

        reward_history.append(total_reward)
        epsilon = max(0.02, epsilon * 0.995)

    final_q = (q1 + q2) / 2

    return final_q, reward_history


# STEP 4: Train Standard Q-Learning for Comparison
def train_standard_q_learning():

    q_table = np.zeros((states, actions))

    alpha = 0.2
    gamma = 0.9
    epsilon = 0.3

    reward_history = []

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

            if done:
                target = reward
            else:
                target = reward + gamma * np.max(
                    q_table[next_state]
                )

            q_table[state, action] += alpha * (
                target - q_table[state, action]
            )

            total_reward += reward
            state = next_state

            if done:
                break

        reward_history.append(total_reward)
        epsilon = max(0.02, epsilon * 0.995)

    return q_table, reward_history


# STEP 5: Run Both Algorithms
double_q, double_rewards = train_double_q_learning()

standard_q, standard_rewards = train_standard_q_learning()


# STEP 6: Calculate Moving Averages
def moving_average(values, window=30):

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


double_average = moving_average(double_rewards)
standard_average = moving_average(standard_rewards)


# STEP 7: Display Results
print("DOUBLE Q-LEARNING COMPARISON")
print("--------------------------------")

print("Total Episodes:", episodes)

print("\nSTANDARD Q-LEARNING")
print("Average Reward:",
      round(np.mean(standard_rewards), 2))

print("Final 50 Episode Reward:",
      round(np.mean(standard_rewards[-50:]), 2))

print("\nDOUBLE Q-LEARNING")
print("Average Reward:",
      round(np.mean(double_rewards), 2))

print("Final 50 Episode Reward:",
      round(np.mean(double_rewards[-50:]), 2))


# STEP 8: Plot Learning Performance
plt.figure(figsize=(11, 6))

plt.plot(
    standard_average,
    label="Standard Q-Learning"
)

plt.plot(
    double_average,
    label="Double Q-Learning"
)

plt.title("Standard vs Double Q-Learning")
plt.xlabel("Episode")
plt.ylabel("30-Episode Moving Average Reward")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# STEP 9: Compare Q-Tables
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, table, title in [
    (axes[0], standard_q, "Standard Q-Learning"),
    (axes[1], double_q, "Double Q-Learning")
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

print("\nDouble Q-Learning Completed Successfully!")
