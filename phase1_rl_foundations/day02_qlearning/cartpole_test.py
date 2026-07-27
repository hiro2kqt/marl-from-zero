# cartpole_test.py - test agent
import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1", render_mode="human")

N_BINS = 30

bins = [
    np.linspace(-2.4,  2.4,  N_BINS + 1),
    np.linspace(-3.0,  3.0,  N_BINS + 1),
    np.linspace(-0.21, 0.21, N_BINS + 1),
    np.linspace(-3.0,  3.0,  N_BINS + 1),
]

def discretize(obs):
    state = []
    for i in range(4):
        bucket = np.digitize(obs[i], bins[i]) - 1
        bucket = np.clip(bucket, 0, N_BINS - 1)
        state.append(bucket)
    return tuple(state)

# load Q-table
Q = np.load("qtable.npy")
print("Q-table loaded.")
print("Q-table shape:", Q.shape)
TEST_EPISODES = 10

for episode in range(TEST_EPISODES):
    obs, _ = env.reset()
    s = discretize(obs)
    done = False
    total_reward = 0

    while not done:
        # always exploit — no exploration when testing
        action = np.argmax(Q[s])

        obs_next, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        s_next = discretize(obs_next)

        s = s_next
        total_reward += reward

    print(f"Test episode {episode+1} | reward: {total_reward:.0f}")

env.close()