
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Define Environment
states = 6
actions = 2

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


# STEP 2: Define Training Function
def train_q_learning(alpha, gamma):

    q_table = np.zeros((states, actions))

    episodes = 300
    epsilon = 0.2
    rewards = []

    for episode in range(episodes):

        state = 0
        total_reward = 0

        for step in range(30):

            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = np.random.randint(actions)
            else:
                action = np.argmax(q_table[state])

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

        rewards.append(total_reward)

        epsilon = max(0.02, epsilon * 0.99)

    return q_table, rewards


# STEP 3: Compare Hyperparameter Combinations
alpha_values = [0.1, 0.3, 0.5, 0.8]
gamma_values = [0.5, 0.7, 0.9, 0.99]

results = []

print("Q-LEARNING HYPERPARAMETER OPTIMIZATION")
print("--------------------------------------")

for alpha in alpha_values:

    for gamma in gamma_values:

        q_table, rewards = train_q_learning(alpha, gamma)

        average_reward = np.mean(rewards[-50:])

        results.append({
            "alpha": alpha,
            "gamma": gamma,
            "reward": average_reward,
            "q_table": q_table
        })

        print(
            f"Alpha: {alpha:.2f} | "
            f"Gamma: {gamma:.2f} | "
            f"Average Reward: {average_reward:.2f}"
        )


# STEP 4: Identify Best Configuration
best_result = max(results, key=lambda x: x["reward"])

print("\nBEST CONFIGURATION")
print("------------------")
print("Best Alpha:", best_result["alpha"])
print("Best Gamma:", best_result["gamma"])
print("Average Reward:", round(best_result["reward"], 2))


# STEP 5: Prepare Heatmap Data
reward_matrix = np.zeros(
    (len(alpha_values), len(gamma_values))
)

for result in results:

    i = alpha_values.index(result["alpha"])
    j = gamma_values.index(result["gamma"])

    reward_matrix[i, j] = result["reward"]


# STEP 6: Visualize Hyperparameter Optimization
plt.figure(figsize=(9, 6))

plt.imshow(reward_matrix, cmap="viridis", aspect="auto")

plt.colorbar(label="Average Reward")

plt.xticks(
    range(len(gamma_values)),
    gamma_values
)

plt.yticks(
    range(len(alpha_values)),
    alpha_values
)

plt.xlabel("Gamma (Discount Factor)")
plt.ylabel("Alpha (Learning Rate)")

plt.title("Q-Learning Hyperparameter Optimization")

for i in range(len(alpha_values)):
    for j in range(len(gamma_values)):
        plt.text(
            j, i,
            f"{reward_matrix[i, j]:.1f}",
            ha="center",
            va="center",
            color="white"
        )

plt.tight_layout()
plt.show()


# STEP 7: Compare Average Rewards
plt.figure(figsize=(10, 5))

labels = [
    f"A={r['alpha']}, G={r['gamma']}"
    for r in results
]

scores = [r["reward"] for r in results]

plt.bar(range(len(scores)), scores)

plt.xticks(
    range(len(labels)),
    labels,
    rotation=60
)

plt.xlabel("Hyperparameter Combination")
plt.ylabel("Average Reward")

plt.title("Q-Learning Parameter Comparison")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

print("\nHyperparameter Optimization Completed Successfully!")
