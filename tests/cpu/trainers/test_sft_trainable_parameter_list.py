#!/usr/bin/env python
"""``HALO_SFT_TRAINABLE_PARAMETER_LIST``: a single-process SFT run that clips and clears gradients over its trainable
parameters and holds train mode ends on the weights of the run that walks every module per step, and walks none."""

import pytest
import torch
from datasets import Dataset
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM, TrainerCallback
from trl import SFTConfig

from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

SEQ_LEN = 24
STEPS = 5
GRAD_ACCUM = 2
# Below the first steps' gradient norm, so a norm over other parameters would scale the update differently.
MAX_GRAD_NORM = 0.05
# Per optimizer step the stock loop lists the parameters for the clip and for ``zero_grad()``, and re-enters train mode
# on each micro-batch.
STOCK_PARAMETER_WALKS_PER_STEP = 2
STOCK_TRAIN_WALKS_PER_STEP = GRAD_ACCUM


class _Steps(TrainerCallback):
    """Open from the second step's start: the first lists the trainable parameters."""

    def __init__(self):
        self.done, self.active = 0, False

    def on_step_begin(self, args, state, control, **kwargs):
        self.active = self.done >= 1

    def on_train_end(self, args, state, control, **kwargs):
        self.active = False

    def on_step_end(self, args, state, control, **kwargs):
        self.done += 1


def _run(tmp_path, monkeypatch, knob: str) -> tuple[dict[str, torch.Tensor], list[int], nn.Module]:
    """``(final weights, [parameter walks from the root, train-mode calls reaching the last layer], model)``, the
    walks counted over the steps after the first."""
    monkeypatch.setenv("HALO_SFT_TRAINABLE_PARAMETER_LIST", knob)
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=vocab,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    model.get_input_embeddings().weight.requires_grad_(False)
    model.model.layers[0].requires_grad_(False)
    steps, walks = _Steps(), [0, 0]
    named_modules, train = nn.Module.named_modules, nn.Module.train
    last_layer = model.model.layers[-1]

    def counted(self, *args, **kwargs):
        if steps.active and self is model:
            walks[0] += 1
        return named_modules(self, *args, **kwargs)

    def counted_train(self, mode=True):
        if steps.active and self is last_layer:
            walks[1] += 1
        return train(self, mode)

    monkeypatch.setattr(nn.Module, "named_modules", counted)
    monkeypatch.setattr(nn.Module, "train", counted_train)
    trainer = DistributedSFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(tmp_path / knob),
            use_cpu=True,
            bf16=False,
            max_length=SEQ_LEN,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=GRAD_ACCUM,
            max_steps=STEPS,
            max_grad_norm=MAX_GRAD_NORM,
            learning_rate=1e-2,
            logging_steps=STEPS,
            gradient_checkpointing=False,
            use_liger_kernel=False,
            dataloader_num_workers=0,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_dict(
            {"input_ids": [[3 + (i + j) % (vocab - 3) for j in range(SEQ_LEN)] for i in range(64)]}
        ),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        callbacks=[steps],
    )
    trainer.train()
    assert steps.done == STEPS
    monkeypatch.setattr(nn.Module, "named_modules", named_modules)
    monkeypatch.setattr(nn.Module, "train", train)
    return {name: weight.detach().clone() for name, weight in model.state_dict().items()}, walks, model


def test_the_listed_run_ends_on_the_walked_run_s_weights_and_walks_nothing(tmp_path, monkeypatch):
    stock, stock_walks, _ = _run(tmp_path, monkeypatch, "0")
    listed, listed_walks, model = _run(tmp_path, monkeypatch, "1")

    counted_steps = STEPS - 1
    assert stock_walks[0] >= counted_steps * STOCK_PARAMETER_WALKS_PER_STEP, "the control: the stock loop walks"
    assert stock_walks[1] >= counted_steps * STOCK_TRAIN_WALKS_PER_STEP, "the control: the stock loop walks"
    assert listed_walks == [0, 0]
    assert stock.keys() == listed.keys()
    for name, weight in stock.items():
        assert torch.equal(listed[name], weight), name
    assert "train" not in vars(model) and "zero_grad" not in vars(model), (
        "the model keeps its own methods after train()"
    )
    assert all(parameter.grad is None for parameter in model.parameters())


def test_an_eval_pass_inside_the_run_is_followed_by_a_full_walk_back_to_train_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_SFT_TRAINABLE_PARAMETER_LIST", "1")
    modes = []

    class _EvalThenStep(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step == 1:
                model.eval()
                modes.append(any(module.training for module in model.modules()))
            elif state.global_step == 2:
                modes.append(all(module.training for module in model.modules()))

    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, vocab_size=vocab, pad_token_id=0, eos_token_id=1,
        )
    )  # fmt: skip
    trainer = DistributedSFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            bf16=False,
            max_length=SEQ_LEN,
            per_device_train_batch_size=2,
            max_steps=2,
            gradient_checkpointing=False,
            use_liger_kernel=False,
            dataloader_num_workers=0,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),  # fmt: skip
        train_dataset=Dataset.from_dict(
            {"input_ids": [[3 + (i + j) % (vocab - 3) for j in range(SEQ_LEN)] for i in range(8)]}
        ),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        callbacks=[_EvalThenStep()],
    )
    trainer.train()
    assert modes == [False, True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
