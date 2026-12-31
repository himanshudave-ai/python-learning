
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Initialize Q-Table
states = 5
actions = 2

q_table = np.zeros((states, actions))

learning_rate = 0.5
discount_factor = 0.9

# STEP 2: Define Environment
# Action 0: Move Left
# Action 1: Move Right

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


# STEP 3: Perform Bellman Updates
update_history = []

print("Q-LEARNING BELLMAN UPDATE ANALYSIS")
print("----------------------------------")

for episode in range(10):

    state = 0

    for step in range(10):

        action = 1

        next_state, reward, done = environment(
            state, action
        )

        old_value = q_table[state, action]

        if done:
            next_max = 0
        else:
            next_max = np.max(q_table[next_state])

        target = reward + discount_factor * next_max

        new_value = old_value + learning_rate * (
            target - old_value
        )

        q_table[state, action] = new_value

        update_history.append(new_value)

        print(
            f"Episode {episode + 1}, "
            f"State {state}, "
            f"Old Q: {old_value:.2f}, "
            f"Target: {target:.2f}, "
            f"New Q: {new_value:.2f}"
        )

        state = next_state

        if done:
            break

# STEP 4: Display Final Q-Table
print("\nFINAL Q-TABLE")
print("-------------")
print(np.round(q_table, 2))

# STEP 5: Visualize Q-Values
plt.figure(figsize=(10, 5))

plt.plot(
    update_history,
    marker="o",
    markersize=3
)

plt.title("Q-Value Updates Using Bellman Equation")
plt.xlabel("Update Number")
plt.ylabel("Q-Value")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 6: Visualize Q-Table Heatmap
plt.figure(figsize=(7, 5))

plt.imshow(q_table, cmap="viridis", aspect="auto")

plt.colorbar(label="Q-Value")
plt.xlabel("Action (0 = Left, 1 = Right)")
plt.ylabel("State")
plt.title("Final Q-Table Heatmap")

for i in range(states):
    for j in range(actions):
        plt.text(
            j, i,
            f"{q_table[i, j]:.2f}",
            ha="center",
            va="center",
            color="white"
        )

plt.tight_layout()
plt.show()

print("\nBellman Update Analysis Completed Successfully!")
