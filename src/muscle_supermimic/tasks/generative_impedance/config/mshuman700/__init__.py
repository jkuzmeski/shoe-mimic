"""Register MS-Human-700 generative impedance tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from muscle_supermimic.tasks.generative_impedance.env_cfg import mshuman700_generative_impedance_env_cfg
from muscle_supermimic.tasks.generative_impedance.runner import (
    GenerativeImpedanceRunner,
    GenerativeImpedanceRunnerCfg,
)


def mshuman700_generative_impedance_rl_cfg() -> GenerativeImpedanceRunnerCfg:
    return GenerativeImpedanceRunnerCfg(
        experiment_name="mshuman700_generative_impedance",
        wm_contact_head=True,
        wm_shoe_prior=True,
        wm_contact_residual=True,
        wm_contact_drift=True,
        impedance_action=True,
        impedance_tau_act=0.05,
        impedance_zeta=0.9,
        impedance_tau_cap_frac=0.12,
        impedance_act_aware=True,
        impedance_unanchor_warmup_iters=1000,
        impedance_unanchor_iters=3000,
        impedance_unanchor_init=0.0,
        impedance_unanchor_final=1.0,
        impedance_unanchor_target="neutral",
        impedance_virtual_vel=True,
        mimic_fade_warmup_iters=1000,
        mimic_fade_iters=3000,
        mimic_fade_final_scale=0.0,
    )


register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Generative-Impedance",
    env_cfg=mshuman700_generative_impedance_env_cfg(digital_shoes=True, passive_mtp=True, anchored_warmup=True),
    play_env_cfg=mshuman700_generative_impedance_env_cfg(
        play=True, digital_shoes=True, passive_mtp=True, anchored_warmup=False
    ),
    rl_cfg=mshuman700_generative_impedance_rl_cfg(),
    runner_cls=GenerativeImpedanceRunner,
)
