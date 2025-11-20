import numpy as np
import matplotlib.pyplot as plt
# res_safempc_Car_nsafe=1_nperf=0_r=1_beta_safety=2_0_28-11-23-17-44-34
# res_safempc_Car_nsafe=2_nperf=0_r=1_beta_safety=2_0_25-11-23-12-01-09
# res_safempc_Car_nsafe=3_nperf=0_r=1_beta_safety=2_0_25-11-23-00-18-55
# res_safempc_Car_nsafe=4_nperf=0_r=1_beta_safety=2_0_24-11-23-20-22-23
# res_safempc_Car_nsafe=5_nperf=0_r=1_beta_safety=2_0_24-11-23-14-13-52
# res_safempc_Car_nsafe=1_nperf=15_r=1_beta_safety=2_0_22-11-23-21-15-41
# res_safempc_Car_nsafe=2_nperf=15_r=1_beta_safety=2_0_21-11-23-14-58-37
# res_safempc_Car_nsafe=3_nperf=15_r=1_beta_safety=2_0_19-11-23-23-20-23
# res_safempc_Car_nsafe=4_nperf=15_r=1_beta_safety=2_0_20-11-23-21-46-42
# res_safempc_Car_nsafe=5_nperf=15_r=1_beta_safety=2_0_23-11-23-16-48-00

if __name__ == "__main__":
    file = np.load(

        'F:/safe-exploration-lqr-4-3/experiments/results_journal/results_rl/res_safempc_Car_nsafe=3_nperf=15_r=1_beta_safety=2_0_07-05-24-01-37-29/results_episode.npy',
        allow_pickle=True).item()

    cc_all = file['inf_gain_all']
    # print(type(cc_all))
    cc_all = np.array(cc_all)
    # print(type(cc_all))
    print(np.shape(cc_all))                                         # (6, 8, 50)
    # print(cc_all[: 0 : 0])
    # print(cc_all)
    # print(file)
    cc_mean_tra_sec = []
    for n_scenarios in range(np.shape(cc_all)[0]):           # 6
        cc_mean_tra = []
        # print(i)
        # print('cc_all',cc_all)
        for n_ep in range(np.shape(cc_all)[1]):
            cc_ij = cc_all[n_scenarios, n_ep , :]             # 第i个场景，所有回合的第一个值
            # print(f"第{i}个环境，第{j}个循环的cc_ij", cc_i)
            cc_mean = cc_ij.mean()
            # print(f"第{n_scenarios}个环境，第{n_ep}个循环的cc_i", cc_mean)
            cc_mean_tra.append(cc_mean)
        # print("cc_mean_tra",cc_mean_tra)

        # cc_mean_tra_sec.append(cc_mean_tra)
        cc_mean_tra_sec.append(cc_mean_tra)
    cc_mean_tra_sec = np.array(cc_mean_tra_sec)
    mean_of_columns = np.mean(cc_mean_tra_sec, axis=0)
    print("cc_mean_tra_sec",mean_of_columns)


    plt.plot(np.arange(1, mean_of_columns.shape[0] + 1), mean_of_columns, "--o", linewidth=1, label="T=1,H=0")

    # 添加横纵坐标的标签
    plt.xlabel("Episodes")
    plt.ylabel("information gain")

    # 添加图例
    plt.legend()

    # 显示图形
    plt.show()