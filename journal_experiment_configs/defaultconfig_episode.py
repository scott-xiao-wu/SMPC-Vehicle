from experiments.journal_experiment_configs.default_config import DefaultConfig
from safe_exploration.utils_casadi import trig_aug, generic_cost, loss_sat, loss_quadratic, cost_dev_safe_perf
from casadi import mtimes, SX
import numpy as np
import sys
import datetime




class DefaultConfigEpisode(DefaultConfig):
    """
    Options class for the exploration setting 探索设置的选项类
    """
    verbose = 2

    ## task options
    task = "episode_setting"  # don't change this

    relative_dynamics = False
    type_perf_traj = "taylor"

    ##GP
    gp_data_path = None  # "random_rollouts_cp.npz"
    gp_ns_in = 4
    gp_ns_out = 4
    gp_nu = 1
    z_sampling_mean = np.array([0., 0., 0., 0.])[None, :]
    z_sampling_std = np.array([1.5, 3, 0.3,6])[None, :]


    m = 150  # subset of data of size m for training / number of inducing points for sparse gp   用于训练的大小 M 的数据子集/稀疏 GP 的诱导点数
    # z_m = np.matlib.repmat(z_sampling_mean,m,1)
    # z_std = np.matlib.repmat(z_sampling_std,m,1)
    Z = None  # np.random.randn(m,gp_ns_in+gp_nu)*z_std + z_m

    kern_types = ["lin_mat52", "lin_mat52", "lin_mat52", "lin_mat52"]  # kernel type  定义了常见的函数类型  lin_mat52 就是我们核函数的公式
    # kern_types = ["rbf","rbf","rbf","rbf"]
    # kern_types = ["mat52","mat52","mat52","mat52"]
    gp_dict_path = None   #可能将超参数保存在这里
    gp_hyp = None         #可能是超参数
    train_gp = True
    lin_trafo_gp_input = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])

    ##environment
    init_std_initial_data = [1., 0.2, 1.5, 0.8]
    init_m_initial_data = [-1, 0.0, 0.0, 0.0]
    rl_immediate_cost = None
    #env_name = "InvertedPendulum"
    env_name = "Car"
    env_options = dict()
    init_std = np.array([.1, .1, 0.1, 0.1])
    init_m = init_m_initial_data
    env_options["init_std"] = init_std
    env_options["init_m"] = init_m
    env_options["M"] = 0.5
    env_options["verbosity"] = 2
    env_options["norm_x"] = np.array([1., 1., 1., 1.])
    env_options["norm_u"] = np.array([1.])
    env_options["plant_noise"] =np.array([0.02, 0.05, 0.02, 0.05]) ** 2

    ##safempc
    beta_safety = 2.0
    n_safe = 1
    n_perf = 0
    lqr_wx_cost = np.diag([.01, 1, 1, 1])  # # old working version however with problems in staying in x direction: np.diag([4, 8, 12, 2])
    lqr_wu_cost = 5 * np.eye(1)  # old working version: 80*np.eye(1)
    lin_prior = True

    # Algorithm = ["safe_mpc", "lqr_only", "tra_mpc"]
    # op_Algo = Algorithm[0]

    type_prior_model = ["True_model", "Zeros", "ill_dynamics"]
    prior = type_prior_model[2]


    solver_type = "safempc"
    tra_mpc = False         # if true，使用传统mpc
    lqr_only = False        # if true，使用lqr
    key_test = False         # if true，在每次训练模式之后开启测试模式
    sample_noise = True    # if true，样本开启噪声
    update_model = True     # if true，更新模型
    max_iteration = 120

    # solver_type = "cautious_mpc"
    # tra_mpc = True         # if true，使用传统mpc
    # lqr_only = False        # if true，使用lqr
    # key_test = False         # if true，在每次训练模式之后开启测试模式
    # sample_noise = True    # if true，样本开启噪声
    # update_model = True     # if true，更新模型
    # max_iteration = 120


    cost_func = None


    # episode settings

    init_mode = None  # random_rollouts , "safe_samples", None
    n_safe_samples = 25
    c_max_probing_init = 4
    c_max_probing_next_state = 2

    n_ep = 8
    n_steps = 60# 不起作用
    n_train = 60
    n_test = 60
    n_run = 0

    n_steps_init = 8
    n_rollouts_init = 5  # 5
    n_scenarios = 1 # 10

    obs_frequency = 1  # Only take an observation every k-th time step (k = obs_frequency)  仅每 k 个时间步长进行一次观测 （k = obs_frequency）

    # general options
    render = False
    visualize = True
    plot_ellipsoids = False
    plot_trajectory = False



    prior_model = dict()
    prior_model["m"] = 0.55
    prior_model["M"] = .55
    prior_model["b"] = 0.0
    prior_model["norm_x"] = np.array([1., 1., 1., 1.])
    prior_model["norm_u"] = np.array([1.])

    """ Setting that results in  "results_rl_init" Nov. 5th
    prior_model = dict()
    prior_model["m"] = 0.4
    prior_model["b"] = 0.0
    """


    save_results = True
    save_vis = True
    save_dir = None  # the directory such that the overall save location is save_path_base/save_dir/
    time_string = datetime.datetime.now().strftime("%d-%m-%y-%H-%M-%S")  # now()方法获取当前日期时间，再调用strftime()方法按照指定的格式进行格式化
    save_path_base = "results_journal/results_rl"#_{time_string}"  # the directory such that the overall save location is save_path_base/save_dir/
    data_savepath = "gp_data"
    save_name_results = None

    def __init__(self, file_path):
        self._generate_save_dir_string()
        super(DefaultConfigEpisode, self).create_savedirs(file_path)

    def _generate_save_dir_string(self):
        if self.save_dir is None:
            if self.solver_type == "safempc":
                self.save_dir = self.solver_type + "_" + self.env_name + "_nsafe=" + str(self.n_safe) + "_nperf=" + str(
                    self.n_perf) + "_r=" + str(self.r) + "_beta_safety=" + str(self.beta_safety).replace(".", "_")
                print(self.save_dir)
            else:
                self.save_dir = self.solver_type + "_" + self.env_name + "_T=" + str(self.T) + "_beta_safety=" + str(
                    self.beta_safety).replace(".", "_")


    def _generate_cost(self):
        idx_angle = 1
        l = 5
        self.env_options["l"] = l

        y_target = 0
        z_target = np.array([y_target, 0, 0.0, 0.0,l])[:, None]  # cart-pos,cart-vel,angle-vel,x_angle,y_angle 转化成5行一列
        W_target = np.diag([20., 0, 0, 0, 5.0]) / 100.

        trigon_augm = lambda m, v: trig_aug(m, v, idx_angle)  #对高斯分布进行三角增强   可以提高对状态变量周期性行为的建模效果

        ## Saturating cost functions (PILCO)   饱和成本函数

        m_cas = SX.sym("mean", (5, 1))
        v_cas = SX.sym("var", (5, 5))


        loss_sat_func = loss_sat(m_cas, v_cas, z_target, W_target)

        cost_stage = lambda m, v, u: loss_sat_func(m, v)
        terminal_cost = lambda m, v: loss_sat_func(m, v)

        ## Quadratic cost functions (standard)
        #cost_stage = lambda m,v,u: loss_quadratic(m,z_target,v,W_target) + 10*mtimes(u.T, u)
        # terminal_cost = lambda m,v: loss_quadratic(m,z_target,v,W_target)

        # cost = lambda p_0,u_0,p_all,q_all,mu_perf,sigma_perf,k_ff_all,k_fb_ctrl,k_fb_perf,k_ff_perf:  \
        #                 generic_cost(mu_perf,sigma_perf,k_ff_perf,cost_stage,terminal_cost,state_trafo = trigon_augm)

        w_rl_cost = 100.0
        self.rl_immediate_cost = lambda state: w_rl_cost * ((state[0] -0) ** 2)

        if self.n_perf > 0:
            cost = lambda p_0, u_0, p_all, q_all, k_ff_safe, k_fb_safe, \
                                        sigma_safe, mu_perf, sigma_perf, \
                                        gp_pred_sigma_perf, k_fb_perf, k_ff_perf: \
                generic_cost(mu_perf, sigma_perf, k_ff_perf, cost_stage, terminal_cost, state_trafo=trigon_augm)  # + \
            # cost_dev_safe_perf(p_all,mu_perf)

        else:
            cost_stage = lambda m, v, u: loss_sat_func(m, v)
            terminal_cost = lambda m, v: loss_sat_func(m, v)

            cost = lambda p_0, u_0, p_all, q_all, k_ff_safe, k_fb_safe, sigma_safe: \
                generic_cost(p_all, q_all, k_ff_safe, cost_stage, terminal_cost, state_trafo=trigon_augm)

        return cost


    def Quadratic_cost(self):
        idx_angle = 1
        l = 5
        self.env_options["l"] = l

        y_target = 0
        z_target = np.array([y_target, 0, 0.0, 0.0, l])[:,
                   None]  # cart-pos,cart-vel,angle-vel,x_angle,y_angle 转化成5行一列
        W_target = np.diag([20., 0., 0., 0.,5.0]) / 100.

        trigon_augm = lambda m, v: trig_aug(m, v, idx_angle)  # 对高斯分布进行三角增强   可以提高对状态变量周期性行为的建模效果
        w_rl_cost = 100
        self.rl_immediate_cost = lambda state: w_rl_cost * ((state[0] -0) ** 2)
        ## Saturating cost functions (PILCO)   饱和成本函数

        m_cas = SX.sym("mean", (5, 1))
        v_cas = SX.sym("var", (5, 5))

        # loss_sat_func = loss_sat(m_cas, v_cas, z_target, W_target)

        # Quadratic cost functions (standard)
        cost_stage = lambda m, v, u: loss_quadratic(m, z_target, v, W_target) + 10 * mtimes(u.T, u)
        terminal_cost = lambda m, v: loss_quadratic(m, z_target, v, W_target)
        if self.n_perf > 0:
            cost = lambda p_0, u_0, p_all, q_all, k_ff_safe, k_fb_safe, \
                      sigma_safe, mu_perf, sigma_perf, \
                      gp_pred_sigma_perf, k_fb_perf, k_ff_perf: \
            generic_cost(mu_perf, sigma_perf, k_ff_perf, cost_stage, terminal_cost, state_trafo=trigon_augm)
        else:
            cost = lambda p_0, u_0, p_all, q_all, k_ff_safe, k_fb_safe, sigma_safe: \
            generic_cost(p_all, q_all, k_ff_safe, cost_stage, terminal_cost, state_trafo=trigon_augm)

        return cost

    def Tra_mpc_cost(self):
        idx_angle = 1
        l = 5
        self.env_options["l"] = l

        y_target = 0
        z_target = np.array([y_target, 0, 0.0, 0.0, l])[:,
                   None]  # cart-pos,cart-vel,angle-vel,x_angle,y_angle 转化成5行一列
        W_target = np.diag([20., 0., 0., 0.,5.0]) / 100.

        trigon_augm = lambda m, v: trig_aug(m, v, idx_angle)  # 对高斯分布进行三角增强   可以提高对状态变量周期性行为的建模效果
        w_rl_cost = 100
        self.rl_immediate_cost = lambda state: w_rl_cost * ((state[0] -0) ** 2)
        ## Saturating cost functions (PILCO)   饱和成本函数

        m_cas = SX.sym("mean", (5, 1))
        v_cas = SX.sym("var", (5, 5))

        # loss_sat_func = loss_sat(m_cas, v_cas, z_target, W_target)

        # Quadratic cost functions (standard)
        cost_stage = lambda m, v, u: loss_quadratic(m, z_target, v, W_target) + 10 * mtimes(u.T, u)
        terminal_cost = lambda m, v: loss_quadratic(m, z_target, v, W_target)

        cost = lambda p_0, u_0, p_all, q_all, k_ff_safe, k_fb_safe, sigma_safe: \
        generic_cost(p_all, q_all, k_ff_safe, cost_stage, terminal_cost, state_trafo=trigon_augm)

        return cost

