
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Initialize Environment
states = 5
actions = 2

q_table = np.zeros((states, actions))

learning_rate = 0.5
discount_factor = 0.9

epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01

episodes = 500

exploration_history = []
exploitation_history = []
reward_history = []

# STEP 2: Define Environment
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


# STEP 3: Train Using Epsilon-Greedy Strategy
for episode in range(episodes):

    state = 0
    total_reward = 0

    exploration_count = 0
    exploitation_count = 0

    for step in range(20):

        # Exploration or Exploitation
        if np.random.random() < epsilon:

            action = np.random.randint(actions)
            exploration_count += 1

        else:

            action = np.argmax(q_table[state])
            exploitation_count += 1

        next_state, reward, done = environment(
            state, action
        )

        old_value = q_table[state, action]

        if done:
            next_max = 0
        else:
            next_max = np.max(q_table[next_state])

        target = reward + discount_factor * next_max

        q_table[state, action] = old_value + learning_rate * (
            target - old_value
        )

        total_reward += reward
        state = next_state

        if done:
            break

    # Reduce Exploration Over Time
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    exploration_history.append(exploration_count)
    exploitation_history.append(exploitation_count)
    reward_history.append(total_reward)


# STEP 4: Display Training Results
print("EPSILON-GREEDY TRAINING RESULTS")
print("--------------------------------")
print("Total Episodes:", episodes)
print("Final Epsilon:", round(epsilon, 4))
print("Average Reward:", round(np.mean(reward_history), 2))
print("Final Q-Table:")
print(np.round(q_table, 2))


# STEP 5: Visualize Exploration vs Exploitation
plt.figure(figsize=(10, 5))

plt.plot(
    exploration_history,
    label="Exploration Actions"
)

plt.plot(
    exploitation_history,
    label="Exploitation Actions"
)

plt.title("Exploration vs Exploitation")
plt.xlabel("Episode")
plt.ylabel("Number of Actions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# STEP 6: Visualize Epsilon Decay
epsilon_values = [
    max(epsilon_min, 1.0 * (epsilon_decay ** i))
    for i in range(episodes)
]

plt.figure(figsize=(10, 5))

plt.plot(epsilon_values)

plt.title("Epsilon Decay During Training")
plt.xlabel("Episode")
plt.ylabel("Epsilon Value")
plt.grid(True)
plt.tight_layout()
plt.show()


# STEP 7: Visualize Rewards
plt.figure(figsize=(10, 5))

plt.plot(reward_history, alpha=0.5)

plt.title("Reward During Epsilon-Greedy Training")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nEpsilon-Greedy Training Completed Successfully!")
