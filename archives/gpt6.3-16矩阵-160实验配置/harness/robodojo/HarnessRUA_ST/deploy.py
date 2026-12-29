"""XPolicyLab policy entrypoint. Each invocation owns exactly one layout."""


def eval_one_episode(TASK_ENV, model_client):
    from harness_rua.runner.robodojo import run_policy

    if int(getattr(TASK_ENV, "num_envs", 1)) != 1:
        raise ValueError("Run one ARX X5 environment per policy process")
    run_policy(TASK_ENV)


eval_one_episode_batch = eval_one_episode
