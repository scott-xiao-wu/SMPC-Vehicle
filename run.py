import argparse

from safe_exploration.utils_config import loadConfig, create_env, create_solver, get_model_options_from_conf
from safe_exploration.exploration_runner import run_exploration
from safe_exploration.episode_runner import run_episodic
from safe_exploration.uncertainty_propagation_runner import run_uncertainty_propagation
import casadi
from casadi import MX
import gym
def create_parser():
    """ Create the argparser
    这个函数创建并返回一个ArgumentParser对象，用于解析命令行参数。
    具体功能：

    定义了一个命令行参数--scenario_config，用于指定配置文件的路径。
    配置文件定义了各种场景的参数，例如环境、任务类型、MPC（Model Predictive Control）相关配置等。
    """

    parser = argparse.ArgumentParser(description=""" Library for MPC-base Safe Exploration
    of unknown Dynamic Systems using Gaussian Processes \n\n

    Default configurations for the following scenarios exist:


    """)
    parser.add_argument("--scenario_config",
                        default= "journal_experiment_configs/cart_pole_rl_nsafe=3_nperf=15_r=1_beta_safe=2.py", type = str,
                        help= """ Create your own scenario by copying one of the scenarios
                        in the example_configs/ directory and changing the default options.\n
                        Default scenario is cart_pole_rl_nsafe=4_nperf=15_r=1_beta_safe=2.py（see above for explanation) """)

    # parser.add_argument("--scenario_config",
    #                     default= "journal_experiment_configs/cart_pole_rl_cautious_mpc_nperf=15.py", type = str,
    #                     help= """ Create your own scenario by copying one of the scenarios
    #                     in the example_configs/ directory and changing the default options.\n
    #                     Default scenario is cart_pole_rl_cautious_mpc_nperf=15.py（see above for explanation) """)
    return parser


def check_config_conflicts(conf):
    """ Check if there are conflicting options in the Config 这个函数检查配置文件中的选项是否存在冲突。
具体功能：

    Parameters
    ----------
    conf: Config
        The config file

    Returns
    -------
    has_conflict: Bool
        True, if there is a conflict in the config
    conflict_str: String
        The error message

    """

    has_conflict = False
    conflict_str = ""
    if conf.task == "exploration" and not conf.solver_type == "safempc":
        return True, "Exploration task only allowed with safempc solver"
    elif conf.task == "uncertainty_propagation" and not conf.solver_type == "safempc":
        return True, "Uncertainty propagation task only allowed with safempc solver"

    return has_conflict, conflict_str


def run_scenario(args):
    """ Run the specified scenario 主函数，负责运行指定的场景。

    Parameters
    ----------
    args:
        The parsed arguments (see create_parser for details)
    """
    config_path = args.scenario_config
    conf = loadConfig(config_path)

    conflict, conflict_str = check_config_conflicts(conf)
    if conflict:
        raise ValueError("There are conflicting settings: {}".format(conflict_str))

    #env = create_env(conf.env_name, conf.env_options)
    # env = gym.make('lane-keeping-v0')
    # solver, safe_policy = create_solver(conf, env)

    task = conf.task
    if task == "exploration":
        run_exploration(conf, conf.visualize)#,conf.static_exploration,conf.n_iterations,
                        #conf.n_restarts_optimizer,conf.visualize,conf.save_vis,conf.save_path,conf.verify_safety,conf.n_experiments)
        print("exploration1")
    elif task == "episode_setting":
        run_episodic(conf,conf.visualize)
       # print("episode_setting2")
    elif task == "uncertainty_propagation":
        run_uncertainty_propagation(env, solver, conf)
        print("uncertainty_propagation3")

if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    run_scenario(args)
