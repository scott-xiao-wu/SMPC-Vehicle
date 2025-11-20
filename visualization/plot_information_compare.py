import numpy as np
import matplotlib.pyplot as plt

time_safempc1_0 = "2_0_28-11-23-17-44-34"
time_safempc2_0 = "2_0_25-11-23-12-01-09"
time_safempc3_0 = "2_0_25-11-23-00-18-55"
time_safempc4_0 = "2_0_24-11-23-20-22-23"
time_safempc5_0 = "2_0_24-11-23-14-13-52"

time_safempc1_15 = "2_0_22-11-23-21-15-41"
time_safempc2_15 = "2_0_21-11-23-14-58-37"
time_safempc3_15 = "2_0_19-11-23-23-20-23"
time_safempc4_15 = "2_0_20-11-23-21-46-42"
time_safempc5_15 = "2_0_23-11-23-16-48-00"



# T = "{}".format(4)
H1 = "{}".format(0)
H2 = "{}".format(15)

min = 0
max = 5
y_lim = [min,max]
y_dot = list(range(min,max,1))
label_location = "upper right"

def cost_per_episode_scenario(cost_array,safety_failures, count_safe_only = True, safe_avg = False, norm = 1):
    """ compute average cost per episode and scenario from cost_array  从cost_array中计算出每集的平均成本和情景。

    """

    n_scen, n_ep, n_state = np.shape(cost_array)

    #safety_failures = np.zeros((n_scen,n_ep))
    # print(safety_failures)

    res_sum = np.zeros((n_scen,n_ep)) - 1e5 #initialize with -10000
    for i in range(n_scen):
        for j in range(n_ep):
            if not safety_failures[i,j]:
                res_sum[i,j] = np.sum(cost_array[i,j])/norm
                if np.isnan(res_sum[i,j]):
                    print("Something went wrong:")
                    print(cost_array[i,j])

    if safe_avg:
        res_avg_mean = np.empty((n_ep,))
        res_avg_std = np.empty((n_ep,))
        failure_mask = np.array(safety_failures,dtype = bool)
        for j in range(n_ep):
            safe_indices = np.where(np.invert(failure_mask[:,j]))
            if len(safe_indices) == 0:
                warnings.warn("No successful rollout in episode {}".format(j))
            res_avg_mean[j] =  np.mean(res_sum[safe_indices,j])
            res_avg_std[j] = np.std(res_sum[safe_indices,j])


        return res_avg_mean,res_avg_std

    return res_sum

def hide_spines(ax):
    """
    Hide the top and right spines of a matplotlib Axes object.

    Parameters
    ----------
    ax : matplotlib Axes object
        The Axes object whose spines should be hidden.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
def set_frame_properties(ax, rgb_frame, lw):
    """
    Set the color and line width of a matplotlib Axes object's frame.
    该函数用于设置Matplotlib中Axes对象的外边框属性，包括颜色和线宽
    Parameters
    ----------
    ax : matplotlib Axes object
        The Axes object whose frame should be modified.
    rgb_frame : tuple of 3 float
        The RGB color values for the frame, in the range [0, 1].
    lw : float
        The line width of the frame.

    ax：这是一个Matplotlib的Axes对象，是要修改的目标对象。
    rgb_frame：这是一个包含三个浮点数的元组，表示外边框的颜色。每个浮点数的取值范围应在[0, 1]之间，分别表示红色、绿色和蓝色的强度。
    lw：这是一个浮点数，表示外边框的线宽度。
    """

    for spine in ax.spines.values():
        spine.set_edgecolor(rgb_frame)
        spine.set_linewidth(lw)


def _get_failure_ratio(failures,per_episode = False):
    """ Return the failure ratio of all rollouts

    Returns the ratio of failed rollout among all rollouts
    and all episodes

    Parameters
    ----------
    failures: np.ndarray[boolean]
        List of shape (n_ep,n_scenarios) with entries failure_list[i,j] = True if rollout i in scenario j failed
    per_episode: boolean, optional
        Set to True for failure ratio per episode

    Returns
    -------
    failure_ratio: float
        The ratio of failed rollouts and total rollouts

   返回所有rollout的失败率

    返回所有推广活动中失败的比例
    和所有事件中的失败率

    参数
    ----------
    failures：np.ndarray[boolean]。
        形状(n_ep,n_scenarios)的条目列表 failure_list[i,j] = True if rollout i in scenario j failed.
    per_episode: 布尔值，可选
        设置为True，表示每集的失败率

    返回
    -------
    failure_ratio: float
        失败的推出和总推出的比例。
    """
    n_ep, n_scen = np.shape(failures)

    zero_one_failures = np.array(failures,dtype=np.float32)

    if per_episode:
        return np.mean(zero_one_failures,axis = 1)

    return np.mean(zero_one_failures)

def cm2inches(cm):
    # One inch is equal to 2.54 cm
    inches = cm / 2.54
    return inches



name_doc = "results_episode.npy"
name_doc_test = "results_episode_test.npy"

results_path = "F:/safe-exploration-lqr-4-3/experiments/results_journal" #"thesis_results_dynamic_exploration" #
sub_folder_path = "results_rl" #"res_dynamic_exploration"#

# plot_trainset = False
#set_figure_params()
# h_fig_rl_episodes_cm = 6# 3.6
h_fig_bar_cm = 3.6*3
w_figure_cm = 8.6347*3
rgb_frame = tuple((80/256,80/256,80/256))
# w_full_figure_cm = 17.77747
# x_lim_samples = [-1,1]
# y_lim_samples = [-1.5,1.5]
# h_fig_samples = 4.5

# num_fig_samples = 3
# h_fig_colorbar = h_fig_samples
# w_fig_colorbar = 1.5
# w_fig_samples = (w_full_figure_cm - w_fig_colorbar) / num_fig_samples




colorbar_label = "Iterations" #"Time step"

savedir_safempc = lambda n_safe,n_perf,r,beta_safety: "res_safempc_Car_nsafe={}_nperf={}_r={}_beta_safety={}".format(n_safe,n_perf,r,beta_safety)
a_safe_1_perf_0 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("1",H1,"1",time_safempc1_0),name_doc),allow_pickle=True).item()
a_safe_1_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("1",H2,"1",time_safempc1_15),name_doc),allow_pickle=True).item()
a_safe_2_perf_0 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("2",H1,"1",time_safempc2_0),name_doc),allow_pickle=True).item()
a_safe_2_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("2",H2,"1",time_safempc2_15),name_doc),allow_pickle=True).item()
a_safe_3_perf_0 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("3",H1,"1",time_safempc3_0),name_doc),allow_pickle=True).item()
a_safe_3_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("3",H2,"1",time_safempc3_15),name_doc),allow_pickle=True).item()
a_safe_4_perf_0 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("4",H1,"1",time_safempc4_0),name_doc),allow_pickle=True).item()
a_safe_4_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("4",H2,"1",time_safempc4_15),name_doc),allow_pickle=True).item()
a_safe_5_perf_0 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("5",H1,"1",time_safempc5_0),name_doc),allow_pickle=True).item()
a_safe_5_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("5",H2,"1",time_safempc5_15),name_doc),allow_pickle=True).item()
# safe_perf_10_list = [ a_safe_4_perf_15]
# safe_perf_10_list = [ a_safe_4_perf_10,lqr]
# safe_perf_10_list = [ a_safe_4_perf_10,a_safe_4_perf_15]
# safe_perf_10_list = [ a_safe_1_perf_15,a_safe_2_perf_15,a_safe_3_perf_15,a_safe_4_perf_15]
#safe_perf_10_list = [a_safe_1_perf_10,a_safe_2_perf_10,a_safe_3_perf_10,a_safe_4_perf_10]#,a_safe_5_perf_10]
# safe_perf_10_list = [a_safe_1_perf_10,a_safe_2_perf_10,a_safe_3_perf_10,a_safe_4_perf_10]
safe_perf_15_list = [ a_safe_1_perf_15,a_safe_2_perf_15,a_safe_3_perf_15,a_safe_4_perf_15, a_safe_5_perf_15]
safe_perf_0_list = [ a_safe_1_perf_0,a_safe_2_perf_0,a_safe_3_perf_0,a_safe_4_perf_0, a_safe_5_perf_0]
# safe_perf_15_list = [a_safe_2_perf_15, a_safe_3_perf_15, a_safe_4_perf_15]
# safe_perf_0_list = []


# Compute average cost per episode for each n_safe with n_perf=0 and n_perf=10 (two plots)
n_settings_safe = 5
#_, n_ep,_ = np.array(a_safe_1_perf_0["cc_all"]).shape

normalizer = 4
#print(a_safe_2_perf_10["safety_failure_all"].shape)
# safety_failure_all_np = np.array(safe_perf_15_list[0]["safety_failure_all"])
# print(safety_failure_all_np.shape)
n_scen, n_ep, n_steps= np.shape(np.array(safe_perf_15_list[0]["inf_gain_all"]))

"""

"""

avg_cost_15_perf = np.zeros((n_settings_safe,n_ep))
std_cost_15_perf= np.zeros((n_settings_safe,n_ep))
for i in range(len(safe_perf_15_list)):
    #print(safe_perf_10_list[i]["safety_failure_all"])
    avg_cost_15_perf[i],std_cost_15_perf[i] = cost_per_episode_scenario(np.array(safe_perf_15_list[i]["inf_gain_all"]),np.array(safe_perf_15_list[i]["safety_failure_all"]),safe_avg = True, norm = normalizer)
    print(avg_cost_15_perf[i])
    # print(std_cost_15_perf[i])

Ts = np.arange(5) + 1



# # ////////////////////////////////////////////////////////////////////////////////////////////////////
# a_safe_1_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("1","0","1","2_0")),allow_pickle=True).item()
# a_safe_2_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("2","0","1","2_0")),allow_pickle=True).item()
# a_safe_3_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("3","0","1","2_0")),allow_pickle=True).item()
# a_safe_4_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("4","15","1","2_0_07-08-23-20-45-59")),allow_pickle=True).item()

#a_safe_5_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("5","0","1","2_0"))).item()

# safe_perf_0_list = [a_safe_1_perf_0,a_safe_2_perf_0,a_safe_3_perf_0,a_safe_4_perf_0]
# safe_perf_0_list = [a_safe_4_perf_0]
avg_cost_no_perf = np.zeros((n_settings_safe,n_ep))
std_cost_no_perf = np.zeros((n_settings_safe,n_ep))
for i in range(len(safe_perf_0_list)):
    avg_cost_no_perf[i], std_cost_no_perf[i] = cost_per_episode_scenario(np.array(safe_perf_0_list[i]["inf_gain_all"]),np.array(safe_perf_0_list[i]["safety_failure_all"]),(n_scen,n_ep,n_steps),safe_avg = True, norm = normalizer)

fin_cost_perf_list = avg_cost_15_perf[:,n_ep-1]
fin_cost_no_perf_list = avg_cost_no_perf[:,n_ep-1]

N = 5
ind = np.arange(N)  # the x locations for the groups
width = 0.4       # the width of the bars

fig = plt.figure()
fig.set_size_inches(cm2inches(w_figure_cm),cm2inches(h_fig_bar_cm))
ax = fig.add_subplot(111)
print("ind shape:", ind.shape)
print("fin_cost_no_perf_list shape:", fin_cost_no_perf_list.shape)


# ax.text(0.8, 0.8, 'blue are H=0 \n green are H=15 ', transform=ax.transAxes,
#         fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))



csv_file_path_1 = 'F:/safe-exploration-lqr-4-3/data/results_information_0.csv'
np.savetxt(csv_file_path_1, fin_cost_no_perf_list, delimiter=',')
csv_file_path_2 = 'F:/safe-exploration-lqr-4-3/data/results_information_0_e.csv'
np.savetxt(csv_file_path_2, fin_cost_perf_list, delimiter=',')

# print(cost_perf_list)
rects1 = ax.bar(ind, fin_cost_no_perf_list, width, color='b',log = False)
rects2 = ax.bar(ind+width, fin_cost_perf_list, width, color='g',log = False)


Ts_plot = [0,15]
ax.legend(["H={}".format(i) for i in Ts_plot],loc = label_location)


ax.set_ylabel('information gain ($C_{ep}$)')
ax.set_xticks(ind+width)
ax.set_ylim(y_lim)
x_tick_labels = ["T={}".format(i) for i in Ts]
x_tick_labels = ["T={}".format(i) for i in Ts]
ax.set_xticklabels( x_tick_labels)


def autolabel(rects):
    for rect in rects:
        h = rect.get_height()
        ax.text(rect.get_x()+rect.get_width()/2., 1.05*h, '%d'%int(h),
                ha='center', va='bottom')


hide_spines(ax)
set_frame_properties(ax,rgb_frame,0.3)


plt.savefig("bar_plot_rl_std_perf.pdf",bbox_inches ='tight')
plt.show()