# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for DSD token selection and trainer integration."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo import ray_trainer
from verl.trainer.ppo.selective import build_dsd_mask


def test_dsd_keeps_top_40_percent_from_each_direction():
    student = torch.full((2, 10), -10.0)
    delta = torch.tensor(
        [
            [8.0, 7.0, 6.0, -5.0, -4.0, -4.0, -2.0, -1.0, 0.0, -99.0],
            [0.0, 1.0, 3.0, 2.0, 4.0, 5.0, -99.0, -99.0, -99.0, -99.0],
        ]
    )
    mask = (torch.arange(10)[None, :] < torch.tensor([[9], [6]])).long()
    out = build_dsd_mask(student, student + delta, mask)
    assert out.tolist() == [[1, 1, 0, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]]


@pytest.mark.parametrize("mode", ["dsd", "vanilla"])
def test_opd_training_mode_controls_token_mask(mode, monkeypatch):
    cfg = OmegaConf.create(
        {
            "reward_model": {"enable": True, "model": {"path": "teacher"}},
            "algorithm": {"use_kl_in_reward": False},
            "critic": {"enable": False},
            "trainer": {"project_name": "test", "experiment_name": mode, "device": "cpu"},
            "actor_rollout_ref": {
                "hybrid_engine": True,
                "model": {"path": "student"},
                "rollout": {"training_mode": mode, "log_prob_top_k": 0},
            },
        }
    )

    monkeypatch.setattr(ray_trainer, "copy_to_local", lambda path: path)
    monkeypatch.setattr(ray_trainer, "get_generation_config", lambda path: None)
    monkeypatch.setattr(ray_trainer.RayPPOTrainer, "_validate_teacher_student_compat", lambda self, path: path)
    monkeypatch.setattr(ray_trainer.RayPPOTrainer, "_create_dataloader", lambda self, *args: None)
    trainer = ray_trainer.RayPPOTrainer(
        config=cfg,
        tokenizer=SimpleNamespace(eos_token_id=0),
        role_worker_mapping={ray_trainer.Role.ActorRollout: None, ray_trainer.Role.RewardModel: None},
        resource_pool_manager=None,
    )
    assert trainer.use_rm
    assert trainer.use_dsd == (mode == "dsd")
    if mode == "dsd":
        student = torch.full((1, 6), -10.0)
        batch = DataProto.from_dict(
            tensors={
                "old_log_probs": student,
                "teacher_response_log_probs": student + torch.tensor([[3.0, 2.0, 1.0, -1.0, -2.0, 0.0]]),
                "response_mask": torch.ones_like(student, dtype=torch.long),
            },
        )
        metrics = trainer._build_dsd_mask(batch)
        assert batch.batch["student_opd_mask"].tolist() == [[1, 1, 0, 0, 1, 0]]
        assert metrics["selective/effective_tokens"] == 3
        assert metrics["selective/effective_token_ratio"] == 0.5


def test_rollout_teacher_metrics_skip_padding():
    teacher = torch.log(torch.tensor([[0.5, 1e-5, 0.2, float("nan")]], dtype=torch.float64))
    old = torch.log(torch.tensor([[0.6, 0.1, 0.1, 0.3]], dtype=torch.float64))
    batch = DataProto.from_dict(
        tensors={
            "old_log_probs": old,
            "teacher_response_log_probs": teacher,
            "response_mask": torch.tensor([[1, 1, 1, 0]]),
        }
    )
    metrics = ray_trainer.RayPPOTrainer._rollout_teacher_metrics(None, batch)
    torch.testing.assert_close(metrics["selective/rollout_teacher_lowprob_frac"], 1 / 3)
    torch.testing.assert_close(metrics["selective/rollout_teacher_logp_mean"], teacher[0, :3].mean().item())
    torch.testing.assert_close(metrics["selective/rollout_rkl_per_token"], (old - teacher)[0, :3].mean().item())
