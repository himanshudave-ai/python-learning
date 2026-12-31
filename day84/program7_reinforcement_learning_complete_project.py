
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# DAY 84 - COMPLETE REINFORCEMENT LEARNING PROJECT
# Q-Learning vs SARSA vs Double Q-Learning
# ==================================================

# STEP 1: Environment Configuration

STATES = 7
ACTIONS = 2
EPISODES = 500
MAX_STEPS = 30

ALPHA = 0.2
GAMMA = 0.9
INITIAL_EPSILON = 0.3
MIN_EPSILON = 0.02
EPSILON_DECAY = 0.995


# STEP 2: Define Environment

def environment(state, action):

    if action == 1:
        next_state = min(state + 1, STATES - 1)
    else:
        next_state = max(state - 1, 0)

    if next_state == STATES - 1:
        reward = 100
        done = True
    else:
        reward = -1
        done = False

    return next_state, reward, done


# STEP 3: Epsilon-Greedy Policy

def choose_action(q_table, state, epsilon):

    if np.random.random() < epsilon:
        return np.random.randint(ACTIONS)

    return int(np.argmax(q_table[state]))


# STEP 4: Q-Learning Algorithm

def train_q_learning(seed):

    np.random.seed(seed)

    q_table = np.zeros((STATES, ACTIONS))
    reward_history = []

    epsilon = INITIAL_EPSILON

    for episode in range(EPISODES):

        state = 0
        total_reward = 0

        for step in range(MAX_STEPS):

            action = choose_action(
                q_table, state, epsilon
            )

            next_state, reward, done = environment(
                state, action
            )

            if done:
                target = reward
            else:
                target = reward + GAMMA * np.max(
                    q_table[next_state]
                )

            q_table[state, action] += ALPHA * (
                target - q_table[state, action]
            )

            total_reward += reward
            state = next_state

            if done:
                break

        reward_history.append(total_reward)

        epsilon = max(
            MIN_EPSILON,
            epsilon * EPSILON_DECAY
        )

    return q_table, reward_history


# STEP 5: SARSA Algorithm

def train_sarsa(seed):

    np.random.seed(seed)

    q_table = np.zeros((STATES, ACTIONS))
    reward_history = []

    epsilon = INITIAL_EPSILON

    for episode in range(EPISODES):

        state = 0

        action = choose_action(
            q_table, state, epsilon
        )

        total_reward = 0

        for step in range(MAX_STEPS):

            next_state, reward, done = environment(
                state, action
            )

            if done:
                target = reward

            else:
                next_action = choose_action(
                    q_table, next_state, epsilon
                )

                target = reward + GAMMA * q_table[
                    next_state, next_action
                ]

            q_table[state, action] += ALPHA * (
                target - q_table[state, action]
            )

            total_reward += reward

            if done:
                break

            state = next_state
            action = next_action

        reward_history.append(total_reward)

        epsilon = max(
            MIN_EPSILON,
            epsilon * EPSILON_DECAY
        )

    return q_table, reward_history


# STEP 6: Double Q-Learning Algorithm

def train_double_q_learning(seed):

    np.random.seed(seed)

    q1 = np.zeros((STATES, ACTIONS))
    q2 = np.zeros((STATES, ACTIONS))

    reward_history = []

    epsilon = INITIAL_EPSILON

    for episode in range(EPISODES):

        state = 0
        total_reward = 0

        for step in range(MAX_STEPS):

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
                    best_action = np.argmax(
                        q1[next_state]
                    )

                    target = reward + GAMMA * q2[
                        next_state, best_action
                    ]

                q1[state, action] += ALPHA * (
                    target - q1[state, action]
                )

            else:

                if done:
                    target = reward

                else:
                    best_action = np.argmax(
                        q2[next_state]
                    )

                    target = reward + GAMMA * q1[
                        next_state, best_action
                    ]

                q2[state, action] += ALPHA * (
                    target - q2[state, action]
                )

            total_reward += reward
            state = next_state

            if done:
                break

        reward_history.append(total_reward)

        epsilon = max(
            MIN_EPSILON,
            epsilon * EPSILON_DECAY
        )

    final_q = (q1 + q2) / 2

    return final_q, reward_history


# STEP 7: Calculate Moving Average

def moving_average(values, window=30):

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


# STEP 8: Train All Three Algorithms

print("TRAINING REINFORCEMENT LEARNING MODELS")
print("--------------------------------------")

q_table, q_rewards = train_q_learning(seed=42)

sarsa_table, sarsa_rewards = train_sarsa(seed=42)

double_table, double_rewards = train_double_q_learning(
    seed=42
)

print("All three models trained successfully!")


# STEP 9: Calculate Performance Metrics

algorithms = {
    "Q-Learning": (q_table, q_rewards),
    "SARSA": (sarsa_table, sarsa_rewards),
    "Double Q-Learning": (double_table, double_rewards)
}

print("\nFINAL PERFORMANCE COMPARISON")
print("--------------------------------------")

performance = {}

for name, (table, rewards) in algorithms.items():

    average_reward = np.mean(rewards)

    final_reward = np.mean(rewards[-50:])

    best_reward = np.max(rewards)

    performance[name] = {
        "average": average_reward,
        "final": final_reward,
        "best": best_reward
    }

    print(f"\n{name}")
    print("Average Reward:", round(average_reward, 2))
    print("Final 50 Episode Reward:", round(final_reward, 2))
    print("Best Episode Reward:", round(best_reward, 2))


# STEP 10: Identify Best Performing Algorithm

best_algorithm = max(
    performance,
    key=lambda name: performance[name]["average"]
)

print("\nBEST ALGORITHM BASED ON AVERAGE REWARD")
print("--------------------------------------")
print("Algorithm:", best_algorithm)
print(
    "Average Reward:",
    round(performance[best_algorithm]["average"], 2)
)


# STEP 11: Plot Training Performance

plt.figure(figsize=(11, 6))

plt.plot(
    moving_average(q_rewards),
    label="Q-Learning",
    linewidth=2
)

plt.plot(
    moving_average(sarsa_rewards),
    label="SARSA",
    linewidth=2
)

plt.plot(
    moving_average(double_rewards),
    label="Double Q-Learning",
    linewidth=2
)

plt.title("Complete Reinforcement Learning Comparison")
plt.xlabel("Episode")
plt.ylabel("30-Episode Moving Average Reward")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# STEP 12: Compare Average Rewards

names = list(performance.keys())

average_values = [
    performance[name]["average"]
    for name in names
]

plt.figure(figsize=(9, 5))

bars = plt.bar(names, average_values)

plt.title("Average Reward Comparison")
plt.xlabel("Reinforcement Learning Algorithm")
plt.ylabel("Average Reward")

plt.xticks(rotation=15)

for bar, value in zip(bars, average_values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# STEP 13: Visualize Learned Q-Tables

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)

for ax, name, table in zip(
    axes,
    algorithms.keys(),
    [
        q_table,
        sarsa_table,
        double_table
    ]
):

    image = ax.imshow(
        table,
        cmap="viridis",
        aspect="auto"
    )

    ax.set_title(name)
    ax.set_xlabel("Action")
    ax.set_ylabel("State")

    for i in range(STATES):
        for j in range(ACTIONS):

            ax.text(
                j,
                i,
                f"{table[i, j]:.1f}",
                ha="center",
                va="center",
                color="white"
            )

    fig.colorbar(image, ax=ax)

plt.suptitle("Learned Q-Value Comparison")
plt.tight_layout()
plt.show()


# STEP 14: Display Final Project Summary

print("\n======================================")
print("COMPLETE REINFORCEMENT LEARNING PROJECT")
print("======================================")

print("Total Episodes:", EPISODES)
print("Total States:", STATES)
print("Available Actions:", ACTIONS)

print("\nAlgorithms Compared:")
print("1. Q-Learning")
print("2. SARSA")
print("3. Double Q-Learning")

print("\nBest Performing Algorithm:", best_algorithm)

print("\nAll Models Executed Successfully!")
print("Day 84 Project Completed Successfully!")
