from typing import Dict

from .chord_sweep import ChordSweepExperiment
from .experiment import Experiment
from .gamma_mf_filling_sweep import GammaMfFillingSweepExperiment
from .maxcut_gamma_mf import MaxcutGammaMfExperiment
from .maxcut_gamma_qaoa import MaxcutGammaQaoaExperiment
from .sampling_vs_rounding import SamplingVsRoundingExperiment

EXPERIMENT_REGISTRY: Dict[str, Experiment] = {
    experiment.NAME: experiment
    for experiment in (
        MaxcutGammaMfExperiment(),
        ChordSweepExperiment(),
        MaxcutGammaQaoaExperiment(),
        SamplingVsRoundingExperiment(),
        GammaMfFillingSweepExperiment(),
    )
}
