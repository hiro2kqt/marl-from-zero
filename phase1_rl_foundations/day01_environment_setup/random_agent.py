import gymnasium as gym
import time

env = gym.make("CartPole-v1", render_mode="human")

for episode in range(5):
    obs, info = env.reset()          # start a new episode
    total_reward = 0
    done = False

    while not done:
        action = env.action_space.sample()   # choose action RANDOMLY
        print("Action: ", action)
        obs, reward, terminated, truncated, info = env.step(action)
        print("Reward: ", reward, "Terminated: ", terminated, "Truncated: ", truncated)
        total_reward += reward
        done = terminated or truncated
        time.sleep(0.5) 
        if done:
            break # add delay to make it easier to observe
        

    print(f"Episode {episode + 1}: reward = {total_reward}")

env.close()