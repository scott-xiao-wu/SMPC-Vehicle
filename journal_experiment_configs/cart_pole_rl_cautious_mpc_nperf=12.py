import warnings
import numpy as np
import datetime

from experiments.journal_experiment_configs.defaultconfig_episode import DefaultConfigEpisode
from os.path import basename, splitext,dirname
from os import makedirs, getcwd

from shutil import copy


class Config(DefaultConfigEpisode):
    """
    Options class for the exploration setting
    """


    # Task
    solver_type = "cautious_mpc"
    # environment


    # safempc
    beta_safety=2.0
    T = 12
    r = 1

    #rl cost function
    cost = None
    ilqr_init = False



    def __init__(self):
        """ """
        super(Config,self).__init__(__file__)
        self.cost = super(Config,self)._generate_cost()




