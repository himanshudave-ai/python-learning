
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Define Grid World
grid_size = 5
number_of_states = grid_size * grid_size
number_of_actions = 4

# Actions: Up, Down, Left, Right
actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

start_state = 0
goal_state = 24

# STEP 2: Initialize Q-Table
q_table = np.zeros(
    (number_of_states, number_of_actions)
)

# STEP 3: Define Environment
def take_action(state, action):

    row = state // grid_size
    col = state % grid_size

    move_row, move_col = actions[action]

    new_row = np.clip(
        row + move_row, 0, grid_size - 1
    )

    new_col = np.clip(
        col + move_col, 0, grid_size - 1
    )

    new_state = new_row * grid_size + new_col

    if new_state == goal_state:
        reward = 100
        done = True
    else:
        reward = -1
        done = False

    return new_state, reward, done


# STEP 4: Set Learning Parameters
learning_rate = 0.1
discount_factor = 0.95
epsilon = 1.0
epsilon_decay = 0.995
minimum_epsilon = 0.01

episodes = 1000
max_steps = 100

episode_rewards = []

# STEP 5: Train Q-Learning Agent
for episode in range(episodes):

    state = start_state
    total_reward = 0

    for step in range(max_steps):

        # Epsilon-Greedy Action Selection
        if np.random.random() < epsilon:
            action = np.random.randint(number_of_actions)
        else:
            action = np.argmax(q_table[state])

        # Perform Action
        new_state, reward, done = take_action(
            state, action
        )

        # Q-Learning Update
        old_value = q_table[state, action]

        if done:
            next_max = 0
        else:
            next_max = np.max(q_table[new_state])

        new_value = old_value + learning_rate * (
            reward + discount_factor * next_max - old_value
        )

        q_table[state, action] = new_value

        state = new_state
        total_reward += reward

        if done:
            break

    episode_rewards.append(total_reward)

    epsilon = max(
        minimum_epsilon,
        epsilon * epsilon_decay
    )

# STEP 6: Test Trained Agent
state = start_state
path = [state]

for step in range(max_steps):

    action = np.argmax(q_table[state])

    new_state, reward, done = take_action(
        state, action
    )

    path.append(new_state)
    state = new_state

    if done:
        break

# STEP 7: Display Results
print("BASIC Q-LEARNING RESULTS")
print("------------------------")

print("Total Episodes:", episodes)
print("Learning Rate:", learning_rate)
print("Discount Factor:", discount_factor)
print("Final Epsilon:", round(epsilon, 4))

print("\nQ-TABLE")
print(np.round(q_table, 2))

print("\nLEARNED AGENT PATH")

for state in path:
    print(
        f"({state // grid_size}, {state % grid_size})",
        end=" -> "
    )

print("\n\nTotal Steps to Reach Goal:", len(path) - 1)

if state == goal_state:
    print("Goal Reached Successfully!")
else:
    print("Goal Not Reached Within Step Limit.")

# STEP 8: Visualize Learning Progress
plt.figure(figsize=(10, 5))

plt.plot(
    episode_rewards,
    alpha=0.4,
    label="Episode Reward"
)

window = 50

if len(episode_rewards) >= window:
    moving_average = np.convolve(
        episode_rewards,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        range(window - 1, episodes),
        moving_average,
        linewidth=2,
        label="50-Episode Moving Average"
    )

plt.title("Q-Learning Training Progress")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 9: Visualize Learned Policy
policy = np.argmax(q_table, axis=1)

arrow_symbols = ["↑", "↓", "←", "→"]

plt.figure(figsize=(7, 7))

for state in range(number_of_states):

    row = state // grid_size
    col = state % grid_size

    if state == goal_state:
        symbol = "G"
    else:
        symbol = arrow_symbols[policy[state]]

    plt.text(
        col,
        grid_size - 1 - row,
        symbol,
        ha="center",
        va="center",
        fontsize=20
    )

plt.xticks(range(grid_size))
plt.yticks(range(grid_size))
plt.title("Learned Q-Learning Policy")
plt.grid(True)
plt.xlim(-0.5, grid_size - 0.5)
plt.ylim(-0.5, grid_size - 0.5)
plt.tight_layout()
plt.show()

print("\nQ-Learning Completed Successfully!")
