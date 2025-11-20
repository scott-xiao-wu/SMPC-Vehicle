#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 20 10:03:14 2017

@author: tkoller
"""

import argparse
import warnings

from safe_exploration.utils_config import loadConfig, create_env, create_solver, get_model_options_from_conf
from safe_exploration.exploration_runner import run_exploration
from safe_exploration.episode_runner import run_episodic
from safe_exploration.uncertainty_propagation_runner import run_uncertainty_propagation
import casadi
from casadi import MX
import gym
from safe_exploration.DDPG import Config,Actor,Critic,ReplayBuffer,DDPG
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
                        default= "journal_experiment_configs/cart_pole_rl_nsafe=3_nperf=5_r=1_beta_safe=2.py", type = str,
                        help= """ Create your own scenario by copying one of the scenarios
                        in the example_configs/ directory and changing the default options.\n
                        Default scenario is cart_pole_rl_nsafe=3_nperf=5_r=1_beta_safe=2.py（see above for explanation) """)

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
    """ Run the specified scenario with different modes based on user input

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


    config = Config()
    agent = DDPG(config)
    while True:
        print("Select mode:")
        print("1: Collect data via SafeMPC to train DDPG")
        print("2: DDPG simulation")
        print("3: Load replay buffer for DDPG")
        print("4: Load previous DDPG network")
        print("5: Continue training DDPG")
        print("6:Exit")
        print("0:safempc")

        mode = int(input("Enter mode (0-6): "))


        if mode == 1:
            save_DDPG = True
            # 1: 通过 SafeMPC 采集数据来训练 DDPG 网络
            run_episodic(conf,conf.visualize,agent=agent)     # 采集数据，还自带了每10 step一次的训练
            if save_DDPG:
                process_name = "safempc"
                agent.save(process_name)
        elif mode == 2:
            # 2: DDPG 仿真
            if not agent.is_train:
                warnings.warn("DDPG is un_trained")
            agent.test(config)
        elif mode == 3:
            # 3: 加载 DDPG 的 replay buffer
            agent.load_rebuffer()
        elif mode == 4:
            # 4: 加载之前训练好的 DDPG 网络
            agent.load_network()
        elif mode == 5:
            # 5: 训练 DDPG 网络
            num_train = 1000
            for i in range(num_train):
                agent.train()
            process_name = "retrain"
            agent.save(process_name)
        elif mode == 6:
            # 退出程序
            print("Exiting...")
            break
        elif mode == 0:
            run_episodic(conf, conf.visualize)
        else:
            print("Invalid mode selected.")



if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    run_scenario(args)
