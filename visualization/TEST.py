import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import viridis
from safe_exploration.environments import InvertedPendulum
import matplotlib as mpl


def plot_sample_set(x_train,z_all,env,y_label = None):
    """ plot the sample set"""

    env.reset()
    z_all = np.array(z_all)
    n_it = z_all.shape[1]
    fig, ax = env.plot_safety_bounds(color="r")
    #fig, ax = plt.subplots(figsize=(8, 6))
    c_spectrum = viridis(np.arange(300))  # 生成300个颜色

    c_spectrum = np.array([mpl.colors.to_rgba(c) for c in c_spectrum])  # 转换为 RGBA 格式
    c_spectrum = c_spectrum.reshape((300, 4))  # 改变形状

    for i in range(n_it):
        s_expl = np.array(z_all)[:,i, :env.n_s]

        env.plot_state(ax, color=c_spectrum[i])

        ax.scatter(s_expl[0, 0], s_expl[0, 1], s=250,color=c_spectrum[i:i+1, :])
    plt.show()
results_path = r"F:\桌面\safe MPC\safe-exploration-master\experiments\results_exploration"
a_T_1 = np.load("{}/res_dynamic_expl_inv_pend_nsafe=4_nperf=0_r=1_beta_safe=2_05-06-23-16-59-01/res_data.npy".format(results_path),allow_pickle=True).item()\
#a_T_1 = dict(np.load("{}/res_dynamic_expl_inv_pend_nsafe=5_nperf=0_r=1_beta_safe=2/data_cartpole.npz".format(results_path),allow_pickle=True))

trainset = np.load("{}/res_dynamic_expl_inv_pend_nsafe=4_nperf=0_r=1_beta_safe=2_05-06-23-16-59-01/l_gp_dict.npz".format(results_path),allow_pickle=True)
x_train = trainset["x"]
y_train = trainset["y"]
z_T_1=a_T_1["z_all"]
env = InvertedPendulum()
plot_sample_set(x_train,z_T_1,env)
plt.show()

