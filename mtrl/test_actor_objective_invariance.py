"""Compare paired DiBS-SAC updates with and without a monotone actor transform."""

import argparse
import json
import math
from inspect import signature
from pathlib import Path
from unittest.mock import Mock, patch

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from mtrl.agent.grad_manipulation import EnvMetadata
from mtrl.replay_buffer import ReplayBufferSample


def load_artifact(path):
    # The repository saves replay arrays and log_alpha as Python objects.
    options = {"weights_only": False} if "weights_only" in signature(torch.load).parameters else {}
    return torch.load(str(path), map_location="cpu", **options)


def fixture(task_id):
    config_dir = Path(__file__).resolve().parent / "config" / "agent"
    config = OmegaConf.create({"agent": OmegaConf.load(config_dir / "dibs_state_sac.yaml"),
                               "env": {"num_envs": 10}})
    for component in ("actor", "critic", "encoder", "multitask"):
        config.agent[component] = OmegaConf.load(config_dir / "components" / ("metaworld_" + component + ".yaml"))
    config.agent.encoder = {"type_to_select": "identity", "identity": config.agent.encoder.identity}
    del config.agent.multitask.task_encoder_cfg
    del config.agent.multitask.multi_head_policy_cfg
    config.agent.optimizers = {
        name: OmegaConf.load(config_dir / "optimizers" / ("metaworld_" + name + ".yaml"))
        for name in ("actor", "critic", "alpha")
    }
    config.agent.actor.hidden_dim = 16
    config.agent.actor.num_layers = 2
    config.agent.encoder_feature_dim = 6
    config.agent.builder.radius = 0.025
    config.agent.multitask.actor_cfg.should_condition_encoder_on_task_info = False
    config.agent.multitask.actor_cfg.should_concatenate_task_info_with_encoder = False
    # A nonconsecutive set checks that the transform selects a task ID, not a row number.
    tasks = torch.tensor(sorted({3, 7, task_id})).repeat(8).view(-1, 1)
    count = len(tasks)
    batch = ReplayBufferSample(
        env_obs=torch.randn(count, 6), action=torch.randn(count, 2).tanh(),
        reward=torch.randn(count, 1), next_env_obs=torch.randn(count, 6),
        not_done=torch.ones(count, 1), task_obs=tasks, buffer_index=np.arange(count),
    )
    return config, batch


def load_replay(path):
    obs, next_obs, action, reward, not_done, task = map(torch.as_tensor, load_artifact(path))
    indices = torch.cat([(task[:, 0] == task_id).nonzero().view(-1)[:16]
                         for task_id in task.unique()]).sort()[0]
    return ReplayBufferSample(
        env_obs=obs[indices].float(), action=action[indices], reward=reward[indices],
        next_env_obs=next_obs[indices].float(), not_done=not_done[indices],
        task_obs=task[indices].long(), buffer_index=indices.numpy(),
    )


def build_agent(config, batch, transform_task=None):
    builder = config.agent.builder
    if builder._target_ != "mtrl.agent.dibs.Agent":
        raise ValueError("The configuration must use the DiBS agent")
    # Hydra 1.0 passes nested configs through. Newer Hydra defaults to recursion.
    if not hydra.__version__.startswith("1.0."):
        builder._recursive_ = False
        builder.agent_cfg._recursive_ = False
    return hydra.utils.instantiate(
        builder, env_obs_shape=list(batch.env_obs.shape[1:]),
        action_shape=list(batch.action.shape[1:]), action_range=[-1.0, 1.0],
        device=torch.device("cpu"), actor_objective_transform_task=transform_task,
    )


def load_checkpoint(agent, model_dir, step):
    for component, name in agent.get_component_name_list_for_checkpointing():
        state = load_artifact(model_dir / "{}_{}.pt".format(name, step))
        if name == "log_alpha":
            with torch.no_grad():
                component.copy_(state)
        else:
            component.load_state_dict(state)
    for optimizer, name in agent.get_optimizer_name_list_for_checkpointing():
        optimizer.load_state_dict(load_artifact(model_dir / "{}_optimizer_{}.pt".format(name, step)))


def check_close(actual, expected, description):
    if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-5):
        error = (actual - expected).abs().max().item()
        raise AssertionError("{} differs (max absolute error {:.3g})".format(description, error))


def record_step(agent, batch, rng_state):
    gradients = {}
    task_gradients = agent._task_gradients
    compute_gradient = agent._compute_gradient

    def record_component(parameters, component_names, **kwargs):
        recorded = []

        def record_tasks(task_loss, *args):
            gradient = task_gradients(task_loss, *args)
            recorded.append((task_loss.detach(), gradient.detach()))
            return gradient

        with patch.object(agent, "_task_gradients", new=record_tasks):
            compute_gradient(parameters=parameters, component_names=component_names, **kwargs)
        ((task_losses, raw_gradients),) = recorded
        gradients[component_names[0]] = (
            task_losses, raw_gradients, torch.nn.utils.parameters_to_vector(
                [parameter.grad for parameter in parameters]
            ).detach(),
        )

    torch.set_rng_state(rng_state)
    with patch.object(agent.agent, "_compute_gradient", new=record_component):
        agent.update(replay_buffer=Mock(sample=Mock(return_value=batch)), logger=Mock(), step=0)
    return gradients


def check_projection(agent):
    parameter = torch.nn.Parameter(torch.ones(1))
    tasks = torch.tensor([[0], [1]])
    metadata = EnvMetadata(tasks, tasks, torch.ones(2, dtype=torch.long))
    # Both unit gradients are +1, so the first step crosses a radius of 1.
    with patch.object(agent, "radius", 1.0):
        agent._compute_gradient(parameter.expand(2, 1), [parameter], 0, ["actor"], metadata)
    check_close(parameter.grad, torch.ones_like(parameter), "projected update")


def nash_directions(loss, raw, new_loss, new_raw):
    import cvxpy as cp

    from mtrl.agent.nashmtl import Agent as NashAgent

    if cp.ECOS not in cp.installed_solvers():
        raise RuntimeError("The Nash-MTL comparison requires the ECOS solver")

    tasks = torch.arange(len(loss)).view(-1, 1)
    metadata = EnvMetadata(tasks, tasks, torch.ones(len(tasks), dtype=torch.long))

    def setup():
        # Run the actual Nash aggregation method on the captured SAC gradients.
        agent = NashAgent.__new__(NashAgent)
        agent.device = torch.device("cpu")
        agent.step = 0
        agent.update_weights_every = 100
        agent.actor_objective_transform_task = None
        agent.optim_niter = 20
        agent.max_norm = 1.0
        agent.n_tasks = len(tasks)
        agent.init_gtg = np.eye(len(tasks))
        agent.prvs_alpha = np.ones(len(tasks), dtype=np.float32)
        agent._init_optim_problem()
        return agent

    def aggregate(agent, task_loss, task_gradients):
        parameters = torch.nn.Parameter(task_gradients.new_zeros(task_gradients.shape[1]))
        # This local linear objective has the same values and gradients at zero.
        local_loss = task_loss + task_gradients.mv(parameters).unsqueeze(1)
        agent._compute_gradient(local_loss, [parameters], 0, ["actor"], metadata)
        return parameters.grad.detach()

    nominal = setup()
    transformed = setup()
    fresh_nominal = aggregate(nominal, loss, raw)
    fresh_transformed = aggregate(transformed, new_loss, new_raw)
    if any(agent.prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
           for agent in (nominal, transformed)):
        raise RuntimeError("Nash-MTL could not solve for fresh weights on this batch")

    # Reuse weights fitted on the nominal batch in both cached comparisons.
    cached_nominal = aggregate(nominal, loss, raw)
    cached_transformed = aggregate(nominal, new_loss, new_raw)
    directions = {
        "nash_fresh": (fresh_nominal, fresh_transformed),
        "nash_cached_nominal_weights": (cached_nominal, cached_transformed),
    }
    solver_details = {label: {"status": agent.prob.status,
                             "weights": agent.prvs_alpha.tolist()}
                      for label, agent in (("before", nominal), ("after", transformed))}
    return directions, solver_details


def direction_and_norm(gradient):
    gradient = gradient.double()
    norm = gradient.norm().item()
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Cannot compare the direction of a zero or nonfinite actor gradient")
    return gradient / norm, norm


def report_diagnostics(args, task_ids, before, after):
    loss, raw, combined = before
    new_loss, new_raw, new_combined = after
    pairs = {"dibs": (combined, new_combined)}
    nash_solver = None
    if args.compare_nash:
        nash_pairs, nash_solver = nash_directions(loss, raw, new_loss, new_raw)
        pairs.update(nash_pairs)

    task_rows = [
        {"task_id": task_id, "loss_before": value.item(), "loss_after": new_value.item(),
         "gradient_norm_before": grad.double().norm().item(),
         "gradient_norm_after": new_grad.double().norm().item()}
        for task_id, value, new_value, grad, new_grad in zip(task_ids, loss, new_loss, raw, new_raw)
    ]
    print("Task   Actor loss before    Actor loss after    Task grad norm before    Task grad norm after")
    for row in task_rows:
        print("{task_id:>4} {loss_before:>19.8g} {loss_after:>19.8g} "
              "{gradient_norm_before:>24.8g} {gradient_norm_after:>22.8g}".format(**row))

    summaries = {}
    vectors = {"task_ids": np.array(task_ids), "task_gradients_before": raw.numpy(),
               "task_gradients_after": new_raw.numpy()}
    print("\nMethod                          Norm before     Norm after         Cosine    Angle (degrees)")
    for method, (old, new) in pairs.items():
        old_direction, old_norm = direction_and_norm(old)
        new_direction, new_norm = direction_and_norm(new)
        distance = min(2.0, (new_direction - old_direction).norm().item())
        summary = {
            "norm_before": old_norm,
            "norm_after": new_norm,
            "norm_ratio": new_norm / old_norm,
            "cosine_similarity": 1 - distance ** 2 / 2,
            "angle_degrees": math.degrees(2 * math.asin(distance / 2)),
            "max_abs_gradient_difference": (new.double() - old.double()).abs().max().item(),
        }
        summaries[method] = summary
        print("{:<30} {norm_before:>13.6g} {norm_after:>14.6g} "
              "{cosine_similarity:>14.9f} {angle_degrees:>18.6g}".format(method, **summary))
        vectors[method + "_gradient_before"] = old.numpy()
        vectors[method + "_gradient_after"] = new.numpy()
        vectors[method + "_direction_before"] = old_direction.numpy()
        vectors[method + "_direction_after"] = new_direction.numpy()

    if nash_solver is not None:
        print("Nash fresh solver status: {} before, {} after".format(
            nash_solver["before"]["status"], nash_solver["after"]["status"]
        ))
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        report = {
            "seed": args.seed, "transformed_task_id": args.task_id, "transform": "x + x^3",
            "run_dir": str(args.run_dir) if args.run_dir is not None else None,
            "checkpoint_step": args.checkpoint_step,
            "replay_chunk": str(args.replay_chunk) if args.replay_chunk is not None else None,
            "task_losses": task_rows, "combined_gradients": summaries,
        }
        if nash_solver is not None:
            report["nash_fresh_solver"] = nash_solver
        (args.output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(args.output_dir / "gradient_vectors.npz", **vectors)
        print("Saved diagnostics and gradient vectors to {}".format(args.output_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, default=8, choices=range(10))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-dir", type=Path, help="trusted MT10 run with config.json and model/")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--replay-chunk", type=Path, help="trusted saved replay .pt file from the run")
    parser.add_argument("--compare-nash", action="store_true", help="compare fresh and cached Nash-MTL weights")
    parser.add_argument("--output-dir", type=Path, help="new directory for JSON diagnostics and NumPy vectors")
    args = parser.parse_args()
    inputs = (args.run_dir, args.checkpoint_step, args.replay_chunk)
    if any(value is not None for value in inputs) and any(value is None for value in inputs):
        parser.error("--run-dir, --checkpoint-step and --replay-chunk must be supplied together")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("--output-dir must be a new directory")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.run_dir is None:
        config, batch = fixture(args.task_id)
    else:
        config = OmegaConf.load(args.run_dir / "config.json")
        batch = load_replay(args.replay_chunk)
    task_ids = batch.task_obs.unique().tolist()
    if args.task_id not in task_ids or len(task_ids) < 2:
        parser.error("replay must include the selected task and at least one other task")

    initialization_rng = torch.get_rng_state()
    original = build_agent(config, batch)
    torch.set_rng_state(initialization_rng)
    transformed = build_agent(config, batch, transform_task=args.task_id)
    if args.run_dir is not None:
        load_checkpoint(original, args.run_dir / "model", args.checkpoint_step)
        load_checkpoint(transformed, args.run_dir / "model", args.checkpoint_step)
    initial_actor = torch.nn.utils.parameters_to_vector(original.agent.actor.parameters()).detach()
    rng_state = torch.get_rng_state()
    baseline = record_step(original, batch, rng_state)
    changed = record_step(transformed, batch, rng_state)
    report_diagnostics(args, task_ids, baseline["actor"], changed["actor"])

    position = task_ids.index(args.task_id)
    loss, raw, combined = baseline["actor"]
    new_loss, new_raw, new_combined = changed["actor"]
    expected_loss = loss.clone()
    expected_loss[position] += loss[position].pow(3)
    check_close(new_loss, expected_loss, "transformed per-task loss")
    multiplier = 1 + 3 * loss[position].square()
    if multiplier.item() <= 1.0001 or raw[position].norm().item() <= 1e-8:
        raise AssertionError("Selected task does not provide a measurable gradient rescaling")
    expected_raw = raw.clone()
    expected_raw[position] *= multiplier
    gradient_scale = expected_raw.norm(dim=1, keepdim=True)
    gradient_scale = torch.where(gradient_scale == 0, torch.ones_like(gradient_scale), gradient_scale)
    check_close(new_raw / gradient_scale, expected_raw / gradient_scale, "chain-rule gradient rescaling")
    check_close(torch.nn.functional.normalize(new_raw), torch.nn.functional.normalize(raw),
                "normalized task gradients")
    if combined.norm().item() <= 1e-8:
        raise AssertionError("Combined actor update is too close to zero")
    check_close(new_combined / combined.norm(), combined / combined.norm(), "combined actor gradient")
    for component in ("critic", "log_alpha"):
        for new, old in zip(changed[component], baseline[component]):
            check_close(new, old, component)
    original_actor = torch.nn.utils.parameters_to_vector(original.agent.actor.parameters()).detach()
    transformed_actor = torch.nn.utils.parameters_to_vector(transformed.agent.actor.parameters()).detach()
    check_close(transformed_actor - initial_actor, original_actor - initial_actor, "actor optimizer step")
    check_projection(original)
    print("PASS  Task {} raw actor gradient scaled by {:.6g}".format(args.task_id, multiplier.item()))
    print("PASS  Actor gradient norm {:.6g}, max paired difference {:.3g}".format(
        combined.norm().item(), (new_combined - combined).abs().max().item()
    ))
    print("PASS  Actor optimizer step, critic and temperature gradients, and nonzero projection")


if __name__ == "__main__":
    main()
