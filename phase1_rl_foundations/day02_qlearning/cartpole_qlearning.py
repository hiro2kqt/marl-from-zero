# cartpole_qlearning.py - training
import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")

N_BINS = 30

bins = [
    np.linspace(-2.4,  2.4,  N_BINS + 1),
    np.linspace(-3.0,  3.0,  N_BINS + 1),
    np.linspace(-0.21, 0.21, N_BINS + 1),
    np.linspace(-3.0,  3.0,  N_BINS + 1),
]

Q = np.zeros([N_BINS] * 4 + [2])

def discretize(obs):
    state = []
    for i in range(4):
        bucket = np.digitize(obs[i], bins[i]) - 1
        bucket = np.clip(bucket, 0, N_BINS - 1)
        state.append(bucket)
    return tuple(state)

EPISODES = 100000
ALPHA = 0.1
GAMMA = 0.99
EPSILON = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01

for episode in range(EPISODES):
    obs, _ = env.reset()
    s = discretize(obs)
    done = False
    total_reward = 0

    while not done:
        # epsilon-greedy action selection
        if np.random.random() < EPSILON:
            action = env.action_space.sample()   # exploration
        else:
            action = np.argmax(Q[s])             # exploitation

        # take action
        obs_next, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        s_next = discretize(obs_next)

        # bellman update
        target = reward + GAMMA * np.max(Q[s_next])
        error  = target - Q[s][action]
        Q[s][action] = Q[s][action] + ALPHA * error

        # move to next state
        s = s_next
        total_reward += reward

    # decay epsilon after each episode
    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)

    # print progress every 500 episodes
    if (episode + 1) % 500 == 0:
        print(f"Episode {episode+1} | reward: {total_reward:.0f} | epsilon: {EPSILON:.3f}")

# save Q-table
np.save("qtable.npy", Q)
print("Q-table saved.")
env.close()