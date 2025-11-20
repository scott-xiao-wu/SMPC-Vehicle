import numpy as np
import matplotlib.pyplot as plt

time_0 = "2_0_09-10-23-12-47-47" # lqr
time_1 = "2_0_22-11-23-21-15-41"
time_2 = "2_0_21-11-23-14-58-37"
time_3 = "2_0_19-11-23-23-20-23"
time_4 = "2_0_20-11-23-21-46-42"
time_5 = "2_0_23-11-23-16-48-00"



T_1 = "{}".format(1)
T_2 = "{}".format(2)
T_3 = "{}".format(3)
T_4 = "{}".format(4)
T_5 = "{}".format(5)

H = "{}".format(15)

min = 0
max = 700
y_lim = [min,max]
y_dot = list(range(min,max,50))
label_location = "upper right"

def cost_per_episode_scenario(cost_array,safety_failures, count_safe_only = True, safe_avg = False, norm = 1):
    """ compute average cost per episode and scenario from cost_array  从cost_array中计算出每集的平均成本和情景。

    """

    n_scen, n_ep, n_steps = np.shape(cost_array)

    #safety_failures = np.zeros((n_scen,n_ep))
    print(safety_failures)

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

    Parameters
    ----------
    ax : matplotlib Axes object
        The Axes object whose frame should be modified.
    rgb_frame : tuple of 3 float
        The RGB color values for the frame, in the range [0, 1].
    lw : float
        The line width of the frame.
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
plot_trainset = False
#set_figure_params()
h_fig_rl_episodes_cm = 6*3# 3.6
# h_fig_bar_cm = 3.6
w_figure_cm = 8.63477*3
w_full_figure_cm = 17.77747
x_lim_samples = [-1,1]
y_lim_samples = [-1.5,1.5]
rgb_frame = tuple((80/256,80/256,80/256))
h_fig_samples = 4.5

num_fig_samples = 3
h_fig_colorbar = h_fig_samples
w_fig_colorbar = 1.5
w_fig_samples = (w_full_figure_cm - w_fig_colorbar) / num_fig_samples




colorbar_label = "Iterations" #"Time step"

savedir_safempc = lambda n_safe,n_perf,r,beta_safety: "res_safempc_Car_nsafe={}_nperf={}_r={}_beta_safety={}".format(n_safe,n_perf,r,beta_safety)

lqr = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("4","15","1",time_0),name_doc),allow_pickle=True).item()
a_safe_1_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc(T_1,H,"1",time_1),name_doc),allow_pickle=True).item()
a_safe_2_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc(T_2,H,"1",time_2),name_doc),allow_pickle=True).item()
a_safe_3_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc(T_3,H,"1",time_3),name_doc),allow_pickle=True).item()
a_safe_4_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc(T_4,H,"1",time_4),name_doc),allow_pickle=True).item()
a_safe_5_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc(T_5,H,"1",time_5),name_doc),allow_pickle=True).item()

# safe_perf_10_list = [ a_safe_4_perf_15]
# safe_perf_10_list = [ a_safe_4_perf_10,lqr]
# safe_perf_10_list = [ a_safe_4_perf_10,a_safe_4_perf_15]
safe_perf_15_list = [lqr, a_safe_1_perf_15,a_safe_2_perf_15,a_safe_3_perf_15,a_safe_4_perf_15,a_safe_5_perf_15]
# safe_perf_15_list = [ a_safe_2_perf_15,a_safe_3_perf_15,a_safe_4_perf_15]
#safe_perf_10_list = [a_safe_1_perf_10,a_safe_2_perf_10,a_safe_3_perf_10,a_safe_4_perf_10]#,a_safe_5_perf_10]
# safe_perf_10_list = [a_safe_1_perf_10,a_safe_2_perf_10,a_safe_3_perf_10,a_safe_4_perf_10]


# Compute average cost per episode for each n_safe with n_perf=0 and n_perf=10 (two plots)
n_settings_safe = 6
#_, n_ep,_ = np.array(a_safe_1_perf_0["cc_all"]).shape

normalizer = 100
#print(a_safe_2_perf_10["safety_failure_all"].shape)
safety_failure_all_np = np.array(safe_perf_15_list[0]["safety_failure_all"])
print(safety_failure_all_np.shape)
n_scen, n_ep, n_steps= np.shape(np.array(safe_perf_15_list[0]["cc_all"]))

"""

"""

avg_cost_10_perf = np.zeros((n_settings_safe,n_ep))
std_cost_10_perf= np.zeros((n_settings_safe,n_ep))
for i in range(len(safe_perf_15_list)):
    #print(safe_perf_10_list[i]["safety_failure_all"])
    avg_cost_10_perf[i],std_cost_10_perf[i] = cost_per_episode_scenario(np.array(safe_perf_15_list[i]["cc_all"]),np.array(safe_perf_15_list[i]["safety_failure_all"]),safe_avg = True, norm = normalizer)
    print(avg_cost_10_perf[i])
    print(std_cost_10_perf[i])
n_it = n_ep
Ts = np.arange(4)+1
fig = plt.figure()

ax = fig.add_subplot(111)


#ax_T_1 = plt.subplot2grid((1, 7), (0, 0), colspan=2)
#ax_T_4 = plt.subplot2grid((1, 7), (0, 2), colspan=2)
#ax_T_5 = plt.subplot2grid((1, 7), (0, 4), colspan=2)
#ax_cb = plt.subplot2grid((1, 7), (0, 6))



ax.set_xlabel('Episode')
ax.set_ylabel('Episode cost ($C_{ep}$)')
#ax.set_yscale('log')


csv_file_path_1 = 'F:/safe-exploration-lqr-4-3/data/lqr.csv'
np.savetxt(csv_file_path_1, avg_cost_10_perf[0], delimiter=',')
csv_file_path_2 = 'F:/safe-exploration-lqr-4-3/data/T_1.csv'
np.savetxt(csv_file_path_2, avg_cost_10_perf[1], delimiter=',')
csv_file_path_1 = 'F:/safe-exploration-lqr-4-3/data/T_2.csv'
np.savetxt(csv_file_path_1, avg_cost_10_perf[2], delimiter=',')
csv_file_path_2 = 'F:/safe-exploration-lqr-4-3/data/T_3.csv'
np.savetxt(csv_file_path_2, avg_cost_10_perf[3], delimiter=',')
csv_file_path_1 = 'F:/safe-exploration-lqr-4-3/data/T_4.csv'
np.savetxt(csv_file_path_1, avg_cost_10_perf[4], delimiter=',')
csv_file_path_1 = 'F:/safe-exploration-lqr-4-3/data/T_5.csv'
np.savetxt(csv_file_path_1, avg_cost_10_perf[5], delimiter=',')



ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[0],"--o",label = "lqr",linewidth = 1, color="gray")
ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[1],"--o",label = "T=1",linewidth = 1, color="green")
ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[2],"--o",label = "T=2",linewidth = 1, color="blue")
ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[3],"--o",label = "T=3",linewidth = 1, color="red")
ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[4],"--o",label = "T=4",linewidth = 1, color="purple")
ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[5],"--o",label = "T=5",linewidth = 1, color="teal")
# ax.plot(np.arange(1,n_it+1),avg_cost_10_perf[0],"--o",label = "T=4",linewidth = 1)


ax.set_ylim(y_lim)
#hide_spines(ax)
ax.set_xticks(np.arange(1,n_it+1))
ax.set_yticks([350,375,400,425,450])
ax.set_yticks(y_dot)
Ts_plot = ["lqr","T=1","T=2", "T=3","T=4","T=5"]
ax.legend(["{}".format(i) for i in Ts_plot],loc = label_location)
#x_tick_labels = ["T={}".format(i) for i in Ts_plot]
#ax.set_xticklabels( x_tick_labels)

fig.set_size_inches(cm2inches(w_figure_cm),cm2inches(h_fig_rl_episodes_cm))
plt.savefig("plot_rl_perf_episodes.pdf",bbox_inches ='tight')


# # ////////////////////////////////////////////////////////////////////////////////////////////////////
# # a_safe_1_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("1","0","1","2_0")),allow_pickle=True).item()
# # a_safe_2_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("2","0","1","2_0")),allow_pickle=True).item()
# # a_safe_3_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("3","0","1","2_0")),allow_pickle=True).item()
# # a_safe_4_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("4","15","1","2_0_07-08-23-20-45-59")),allow_pickle=True).item()
#
# #a_safe_5_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("5","0","1","2_0"))).item()
#
# # safe_perf_0_list = [a_safe_1_perf_0,a_safe_2_perf_0,a_safe_3_perf_0,a_safe_4_perf_0]
# # safe_perf_0_list = [a_safe_4_perf_0]
# avg_cost_no_perf = np.zeros((n_settings_safe,n_ep))
# std_cost_no_perf = np.zeros((n_settings_safe,n_ep))
# # for i in range(len(safe_perf_0_list)):
# #     avg_cost_no_perf[i], std_cost_no_perf[i] = cost_per_episode_scenario(np.array(safe_perf_0_list[i]["cc_all"]),np.array(safe_perf_0_list[i]["safety_failure_all"]),(n_scen,n_ep,n_steps),safe_avg = True, norm = normalizer)
#
# fin_cost_perf_list = avg_cost_10_perf[:,n_ep-1]
# fin_cost_no_perf_list = avg_cost_no_perf[:,n_ep-1]
#
# N = 4
# ind = np.arange(N)  # the x locations for the groups
# width = 0.4       # the width of the bars
#
# fig = plt.figure()
# fig.set_size_inches(cm2inches(w_figure_cm),cm2inches(h_fig_bar_cm))
# ax = fig.add_subplot(111)
#
# # print(cost_perf_list)
# rects1 = ax.bar(ind, fin_cost_no_perf_list, width, color='b',log = False)
# rects2 = ax.bar(ind+width, fin_cost_perf_list, width, color='g',log = False)
#
# ax.set_ylabel('Episode cost ($C_{ep}$)')
# ax.set_xticks(ind+width)
# ax.set_ylim([0,500])
# x_tick_labels = ["T={}".format(i) for i in Ts]
# x_tick_labels = ["T={}".format(i) for i in Ts]
# ax.set_xticklabels( x_tick_labels)
#
#
# def autolabel(rects):
#     for rect in rects:
#         h = rect.get_height()
#         ax.text(rect.get_x()+rect.get_width()/2., 1.05*h, '%d'%int(h),
#                 ha='center', va='bottom')
#
#
# hide_spines(ax)
# set_frame_properties(ax,rgb_frame,0.3)
#
#
plt.savefig("bar_plot_rl_std_perf.pdf",bbox_inches ='tight')
plt.show()