import gym
from matplotlib import pyplot as plt


env = gym.make('lane-keeping-v0')
env.reset()
for _ in range(10000):
    #action = env.action_type.actions_indexes["SLOWER"]
    #action = env.action_space.sample()
    action=[-0.2]
    obs, reward, done, truncated = env.step(action)
    env.render()
plt.imshow(env.render())
plt.show()
# import gym
# from matplotlib import pyplot as plt
#
# env = gym.make('CarRacing-v2')
# obs = env.reset()
#
# for _ in range(10000):
#     action = env.action_space.sample()
#     obs, reward, done, truncated, info= env.step(action)
#     env.render()
#
#     # plt.imshow(env.render())
#     # plt.show()
#
#     if done:
#         break
#
# env.close()
