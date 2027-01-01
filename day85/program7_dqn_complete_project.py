
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random

# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

np.random.seed(42)
random.seed(42)

GRID_SIZE = 5
STATE_SIZE = 2
ACTION_SIZE = 4

EPISODES = 700
MAX_STEPS = 50
BATCH_SIZE = 32

GAMMA = 0.95
LEARNING_RATE = 0.01

EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.992

TARGET_UPDATE = 20
BUFFER_SIZE = 5000

GOAL = np.array([4, 4])
OBSTACLES = {(1, 1), (2, 1), (3, 1), (3, 3)}

# ==========================================
# STEP 2: GRIDWORLD ENVIRONMENT
# ==========================================

class GridWorld:

    def reset(self):
        self.position = np.array([0, 0])
        return self.position.astype(float) / (GRID_SIZE - 1)

    def step(self, action):

        moves = [
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1]
        ]

        new_position = self.position + moves[action]

        new_position = np.clip(
            new_position, 0, GRID_SIZE - 1
        )

        if tuple(new_position) not in OBSTACLES:
            self.position = new_position

        if np.array_equal(self.position, GOAL):
            return self.position.astype(float) / 4, 10, True

        return self.position.astype(float) / 4, -0.1, False


# ==========================================
# STEP 3: REPLAY BUFFER
# ==========================================

class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, experience):
        self.buffer.append(experience)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


# ==========================================
# STEP 4: NEURAL NETWORK
# ==========================================

class DQN:

    def __init__(self):

        self.W1 = np.random.randn(STATE_SIZE, 32) * 0.2
        self.b1 = np.zeros((1, 32))

        self.W2 = np.random.randn(32, ACTION_SIZE) * 0.2
        self.b2 = np.zeros((1, ACTION_SIZE))

    def predict(self, states):

        hidden = np.maximum(
            0, states @ self.W1 + self.b1
        )

        return hidden @ self.W2 + self.b2

    def train(self, states, actions, targets):

        hidden = np.maximum(
            0, states @ self.W1 + self.b1
        )

        predictions = hidden @ self.W2 + self.b2

        errors = predictions[
            np.arange(len(actions)), actions
        ] - targets

        loss = np.mean(errors ** 2)

        d_output = np.zeros_like(predictions)

        d_output[
            np.arange(len(actions)), actions
        ] = 2 * errors / len(actions)

        dW2 = hidden.T @ d_output
        db2 = np.sum(d_output, axis=0, keepdims=True)

        d_hidden = d_output @ self.W2.T
        d_hidden[hidden <= 0] = 0

        dW1 = states.T @ d_hidden
        db1 = np.sum(d_hidden, axis=0, keepdims=True)

        # Gradient Clipping
        gradients = [dW1, db1, dW2, db2]

        norm = np.sqrt(
            sum(np.sum(g ** 2) for g in gradients)
        )

        if norm > 1.0:
            scale = 1.0 / norm
            gradients = [g * scale for g in gradients]

        dW1, db1, dW2, db2 = gradients

        self.W1 -= LEARNING_RATE * dW1
        self.b1 -= LEARNING_RATE * db1

        self.W2 -= LEARNING_RATE * dW2
        self.b2 -= LEARNING_RATE * db2

        return loss

    def copy_weights_from(self, other):

        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()

        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()


# ==========================================
# STEP 5: INITIALIZE DQN
# ==========================================

environment = GridWorld()

online_network = DQN()
target_network = DQN()

target_network.copy_weights_from(online_network)

replay_buffer = ReplayBuffer(BUFFER_SIZE)

reward_history = []
loss_history = []

epsilon_history = []

# ==========================================
# STEP 6: ACTION SELECTION
# ==========================================

def choose_action(state, epsilon):

    if random.random() < epsilon:
        return random.randrange(ACTION_SIZE)

    q_values = online_network.predict(
        state.reshape(1, -1)
    )

    return int(np.argmax(q_values[0]))


# ==========================================
# STEP 7: DQN TRAINING
# ==========================================

for episode in range(EPISODES):

    state = environment.reset()

    total_reward = 0
    episode_losses = []

    for step in range(MAX_STEPS):

        action = choose_action(state, EPSILON)

        next_state, reward, done = environment.step(action)

        replay_buffer.add(
            (state, action, reward, next_state, done)
        )

        total_reward += reward

        state = next_state

        # Experience Replay Training
        if len(replay_buffer) >= BATCH_SIZE:

            batch = replay_buffer.sample(BATCH_SIZE)

            states = np.array([x[0] for x in batch])
            actions = np.array([x[1] for x in batch])
            rewards = np.array([x[2] for x in batch])

            next_states = np.array([x[3] for x in batch])
            dones = np.array([x[4] for x in batch])

            # Target Network Q-Values
            next_q_values = target_network.predict(next_states)

            targets = (
                rewards
                + GAMMA
                * (1 - dones)
                * np.max(next_q_values, axis=1)
            )

            loss = online_network.train(
                states, actions, targets
            )

            episode_losses.append(loss)

        if done:
            break

    reward_history.append(total_reward)

    if episode_losses:
        loss_history.append(np.mean(episode_losses))
    else:
        loss_history.append(0)

    # Epsilon Decay
    EPSILON = max(
        EPSILON_MIN,
        EPSILON * EPSILON_DECAY
    )

    epsilon_history.append(EPSILON)

    # Target Network Synchronization
    if (episode + 1) % TARGET_UPDATE == 0:
        target_network.copy_weights_from(online_network)

    if (episode + 1) % 100 == 0:
        print(
            f"Episode: {episode + 1} | "
            f"Reward: {total_reward:.2f} | "
            f"Epsilon: {EPSILON:.3f}"
        )


# ==========================================
# STEP 8: TEST TRAINED AGENT
# ==========================================

state = environment.reset()

test_reward = 0
path = [environment.position.copy()]

for step in range(MAX_STEPS):

    q_values = online_network.predict(
        state.reshape(1, -1)
    )

    action = int(np.argmax(q_values[0]))

    state, reward, done = environment.step(action)

    test_reward += reward

    path.append(environment.position.copy())

    if done:
        break

path = np.array(path)

# ==========================================
# STEP 9: DISPLAY RESULTS
# ==========================================

print("\nCOMPLETE DQN PROJECT RESULTS")
print("--------------------------------")

print("Total Episodes:", EPISODES)
print("Replay Buffer Size:", len(replay_buffer))
print("Final Epsilon:", round(EPSILON, 4))

print(
    "Average Last 50 Rewards:",
    round(np.mean(reward_history[-50:]), 3)
)

print("Test Reward:", round(test_reward, 3))
print("Test Steps:", len(path) - 1)

print("Goal Reached:", np.array_equal(environment.position, GOAL))

print("\nLearned Q-Values at Starting Position:")

print(
    np.round(
        online_network.predict(
            np.array([[0.0, 0.0]])
        ),
        3
    )
)

# ==========================================
# STEP 10: REWARD CURVE
# ==========================================

def moving_average(values, window=30):

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


plt.figure(figsize=(10, 5))

plt.plot(reward_history, alpha=0.3, label="Episode Reward")

plt.plot(
    range(29, EPISODES),
    moving_average(reward_history),
    linewidth=2,
    label="30-Episode Moving Average"
)

plt.title("DQN Training Reward")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# STEP 11: TRAINING LOSS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.title("DQN Training Loss")
plt.xlabel("Episode")
plt.ylabel("Mean Squared Error")
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# STEP 12: LEARNED PATH
# ==========================================

plt.figure(figsize=(7, 7))

for obstacle in OBSTACLES:
    plt.scatter(
        obstacle[1],
        GRID_SIZE - 1 - obstacle[0],
        marker="s",
        s=500,
        color="black"
    )

plt.scatter(
    0, 4,
    color="green",
    s=150,
    label="Start"
)

plt.scatter(
    4, 0,
    color="red",
    s=150,
    label="Goal"
)

plt.plot(
    path[:, 1],
    GRID_SIZE - 1 - path[:, 0],
    marker="o",
    linewidth=2,
    label="Agent Path"
)

plt.xticks(range(GRID_SIZE))
plt.yticks(range(GRID_SIZE))

plt.title("DQN Learned Navigation Path")
plt.xlabel("Column")
plt.ylabel("Row")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nComplete DQN Project Completed Successfully!")
