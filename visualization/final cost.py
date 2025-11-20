import numpy as np
import matplotlib.pyplot as plt

time_safempc1_15 = "2_0_22-11-23-21-15-41"
time_safempc2_15 = "2_0_21-11-23-14-58-37"
time_safempc3_15 = "2_0_19-11-23-23-20-23"
time_safempc4_15 = "2_0_20-11-23-21-46-42"
time_safempc5_15 = "2_0_23-11-23-16-48-00"





# T = "{}".format(4)
H1 = "{}".format(15)
H2 = "{}".format(15)

min = 0
max = 200
y_lim = [min,max]
y_dot = list(range(min,max,50))
label_location = "upper right"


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
a_safe_1_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("1",H1,"1",time_safempc1_15),name_doc),allow_pickle=True).item()
a_safe_1_perf_15_test = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("1",H2,"1",time_safempc1_15),name_doc_test),allow_pickle=True).item()
a_safe_2_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("2",H1,"1",time_safempc2_15),name_doc),allow_pickle=True).item()
a_safe_2_perf_15_test = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("2",H2,"1",time_safempc2_15),name_doc_test),allow_pickle=True).item()
a_safe_3_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("3",H1,"1",time_safempc3_15),name_doc),allow_pickle=True).item()
a_safe_3_perf_15_test = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("3",H2,"1",time_safempc3_15),name_doc_test),allow_pickle=True).item()
a_safe_4_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("4",H1,"1",time_safempc4_15),name_doc),allow_pickle=True).item()
a_safe_4_perf_15_test = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("4",H2,"1",time_safempc4_15),name_doc_test),allow_pickle=True).item()
a_safe_5_perf_15 = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("5",H1,"1",time_safempc5_15),name_doc),allow_pickle=True).item()
a_safe_5_perf_15_test = np.load("{}/{}/{}/{}".format(results_path,sub_folder_path,savedir_safempc("5",H2,"1",time_safempc5_15),name_doc_test),allow_pickle=True).item()
# safe_perf_10_list = [ a_safe_4_perf_15]
# safe_perf_10_list = [ a_safe_4_perf_10,lqr]
# safe_perf_10_list = [ a_safe_4_perf_10,a_safe_4_perf_15]
# safe_perf_10_list = [ a_safe_1_perf_15,a_safe_2_perf_15,a_safe_3_perf_15,a_safe_4_perf_15]
#safe_perf_10_list = [a_safe_1_perf_10,a_safe_2_perf_10,a_safe_3_perf_10,a_safe_4_perf_10]#,a_safe_5_perf_10]
# safe_perf_10_list = [a_safe_1_perf_10,a_safe_2_perf_10,a_safe_3_perf_10,a_safe_4_perf_10]
safe_perf_15_list = [ a_safe_1_perf_15,a_safe_2_perf_15,a_safe_3_perf_15,a_safe_4_perf_15, a_safe_5_perf_15]
safe_perf_15_list_test = [ a_safe_1_perf_15_test,a_safe_2_perf_15_test,a_safe_3_perf_15_test,a_safe_4_perf_15_test, a_safe_5_perf_15_test]
# safe_perf_15_list = [a_safe_2_perf_15, a_safe_3_perf_15, a_safe_4_perf_15]
# safe_perf_0_list = []


# Compute average cost per episode for each n_safe with n_perf=0 and n_perf=10 (two plots)
n_settings_safe = 5
#_, n_ep,_ = np.array(a_safe_1_perf_0["cc_all"]).shape

normalizer = 100
#print(a_safe_2_perf_10["safety_failure_all"].shape)
safety_failure_all_np = np.array(safe_perf_15_list[0]["safety_failure_all"])
# print(safety_failure_all_np.shape)
n_scen, n_ep, n_steps= np.shape(np.array(safe_perf_15_list[0]["cc_all"]))

def cost_per_episode_scenario(cost_array,safety_failures, count_safe_only = True, safe_avg = False, norm = 1):
    """ compute average cost per episode and scenario from cost_array  从cost_array中计算出每集的平均成本和情景。

    """

    n_scen, n_ep, n_steps = np.shape(cost_array)

    #safety_failures = np.zeros((n_scen,n_ep))
    # print(safety_failures)

    res_sum = np.zeros((n_scen,1)) - 1e5 #initialize with -10000
    for i in range(n_scen):

        if not safety_failures[i,-1]:
            res_sum[i,-1] = np.sum(cost_array[i,-1])/norm
            if np.isnan(res_sum[i,-1]):
                print("Something went wrong:")
                print(cost_array[i,-1])

    if safe_avg:
        res_avg_mean = np.empty((1,))
        res_avg_std = np.empty((1,))
        failure_mask = np.array(safety_failures,dtype = bool)

        safe_indices = np.where(np.invert(failure_mask[:,-1]))
        if len(safe_indices) == 0:
            warnings.warn("No successful rollout in episode {}".format(0))
        res_avg_mean[0] =  np.mean(res_sum[safe_indices,0])
        res_avg_std[0] = np.std(res_sum[safe_indices,0])


        return res_avg_mean,res_avg_std

    return res_sum

avg_cost_15_perf = np.zeros((n_settings_safe,))
std_cost_15_perf = np.zeros((n_settings_safe,))
for i in range(len(safe_perf_15_list)):
    avg_cost, std_cost = cost_per_episode_scenario(
        np.array(safe_perf_15_list[i]["cc_all"]),
        np.array(safe_perf_15_list[i]["safety_failure_all"]),
        safe_avg=True,
        norm=normalizer
    )
    avg_cost_15_perf[i] = avg_cost[0]  # 直接将值赋给数组元素
    std_cost_15_perf[i] = std_cost[0]  # 直接将值赋给数组元素
    print("avg_cost_15_perf:",avg_cost_15_perf[i])

Ts = np.arange(5) + 1



# # ////////////////////////////////////////////////////////////////////////////////////////////////////
# a_safe_1_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("1","0","1","2_0")),allow_pickle=True).item()
# a_safe_2_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("2","0","1","2_0")),allow_pickle=True).item()
# a_safe_3_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("3","0","1","2_0")),allow_pickle=True).item()
# a_safe_4_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("4","15","1","2_0_07-08-23-20-45-59")),allow_pickle=True).item()

#a_safe_5_perf_0 = np.load("{}/{}/{}/results_episode.npy".format(results_path,sub_folder_path,savedir_safempc("5","0","1","2_0"))).item()

# safe_perf_0_list = [a_safe_1_perf_0,a_safe_2_perf_0,a_safe_3_perf_0,a_safe_4_perf_0]
# safe_perf_0_list = [a_safe_4_perf_0]
avg_cost_15_perf_test = np.zeros((n_settings_safe,))
std_cost_15_perf_test = np.zeros((n_settings_safe,))
for i in range(len(safe_perf_15_list_test)):
    avg_cost, std_cost = cost_per_episode_scenario(
        np.array(safe_perf_15_list_test[i]["cc_all"]),
        np.array(safe_perf_15_list_test[i]["safety_failure_all"]),
        safe_avg=True,
        norm=normalizer
    )
    avg_cost_15_perf_test[i] = avg_cost[0]  # 直接将值赋给数组元素
    std_cost_15_perf[i] = std_cost[0]  # 直接将值赋给数组元素
    print("avg_cost_15_perf_test:",avg_cost_15_perf_test[i])


fin_cost_perf_list = avg_cost_15_perf[:]
avg_cost_15_perf_test_list = avg_cost_15_perf_test[:]

N = 5
ind = np.arange(N)  # the x locations for the groups
width = 0.4       # the width of the bars

def cm2inches(cm):
    # One inch is equal to 2.54 cm
    inches = cm / 2.54
    return inches
fig = plt.figure()
fig.set_size_inches(cm2inches(w_figure_cm),cm2inches(h_fig_bar_cm))
ax = fig.add_subplot(111)
print("ind shape:", ind.shape)
print("avg_cost_15_perf_test_list shape:", avg_cost_15_perf_test_list.shape)


# print(cost_perf_list)
rects1 = ax.bar(ind, avg_cost_15_perf_test_list, width, color='b',log = False)
rects2 = ax.bar(ind+width, fin_cost_perf_list, width, color='g',log = False)


ax.legend(["learned model to only exploitation","learned model to exploration and exploitation"],loc = label_location)

ax.set_ylabel('Episode cost ($C_{ep}$)')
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


hide_spines(ax)
set_frame_properties(ax,rgb_frame,0.3)


plt.savefig("bar_plot_rl_std_perf.pdf",bbox_inches ='tight')
plt.show()