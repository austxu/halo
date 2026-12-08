"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import inspect
import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import datasets
import torch
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.env import env_flag
from halo.kernels.head_cross_entropy import head_cross_entropy, warm_head_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import (
    enable_scoped_gradient_checkpointing,
    recompute_plan,
    uses_selective_recompute,
)
from halo.models.host_weights import idle_weights_on_host
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.models.mtp.head import find_mtp_head
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin, ProjectedModel
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")


@dataclass(frozen=True)
class FusedHeadLossOutput:
    """What the fused head loss returns where a model output would be: the loss and the sums its metrics need over
    ``targets`` scored positions. No logits exist."""

    loss: torch.Tensor
    correct: torch.Tensor
    entropy_sum: torch.Tensor
    targets: torch.Tensor


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


def uses_fused_head_loss() -> bool:
    return env_flag("HALO_SFT_FUSED_HEAD_LOSS", True)


def uses_trainable_parameter_list() -> bool:
    return env_flag("HALO_SFT_TRAINABLE_PARAMETER_LIST", True)


@contextmanager
def _train_mode_held(model: torch.nn.Module, trainable: list[torch.nn.Parameter]) -> Iterator[None]:
    """Inside, ``model.train()`` on a model whose root is already in train mode and ``model.zero_grad()`` skip their
    walk over every module: the first returns at once and the second clears ``trainable`` only. ``model.eval()`` and
    ``zero_grad(set_to_none=False)`` keep the stock walk."""
    model.train()

    def train(mode: bool = True) -> torch.nn.Module:
        return model if mode and model.training else type(model).train(model, mode)

    def zero_grad(set_to_none: bool = True) -> None:
        if not set_to_none:
            type(model).zero_grad(model, set_to_none)
            return
        for parameter in trainable:
            parameter.grad = None

    model.train, model.zero_grad = train, zero_grad
    try:
        yield
    finally:
        del model.train, model.zero_grad


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics, outputs, inputs, labels, cp_shard: tuple[int, int] | None, *, training: bool
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    if isinstance(outputs, FusedHeadLossOutput):
        metrics.fraction("mean_token_accuracy", outputs.correct, outputs.targets)
        metrics.fraction("entropy", outputs.entropy_sum, outputs.targets)
    elif labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
        tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


class DistributedSFTTrainer(HiddenStateForwardMixin, DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True
    # All resolved when training starts, on the model, arguments and callbacks the run then holds.
    _fused_head: ProjectedModel | None = None
    _unwrapped: tuple | None = None
    _selective_recompute: bool = False
    _trainable_parameters: list[torch.nn.Parameter] | None = None

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    def train(self, *args, **kwargs):
        self._fused_head = self._resolve_fused_head()
        self._unwrapped = None
        self._selective_recompute = self._uses_selective_recompute()
        with ExitStack() as held:
            if self._selective_recompute:
                # A replayed GEMM is cached in the scope its checkpoint's two passes share.
                enable_scoped_gradient_checkpointing(
                    self.model, gradient_checkpointing_kwargs=self.args.gradient_checkpointing_kwargs or {}
                )
                # The plan spends device memory. A media tower coming back mid-step takes what the step had planned
                # with, so that step spends nothing.
                held.enter_context(
                    idle_weights_on_host(
                        self.model, on_media_restore=lambda: recompute_plan.begin_step(0, self.accelerator.device)
                    )
                )
            if uses_trainable_parameter_list() and get_global_world_size() == 1:
                # The loop's three walks over every module per step cost a LoRA step on short rows a tenth of its time.
                self._trainable_parameters = []
                held.callback(setattr, self, "_trainable_parameters", None)
                held.enter_context(_train_mode_held(self.model, self._trainable_parameters))
            return super().train(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self._trainable_parameters is not None and not self._trainable_parameters:
            # Listed at the first step, after every callback and resume that may add or unfreeze a parameter.
            self._trainable_parameters.extend(p for p in self.model.parameters() if p.requires_grad)
        if not self._selective_recompute or "input_ids" not in inputs:
            return super().training_step(model, inputs, num_items_in_batch)
        recompute_plan.begin_step(inputs["input_ids"].numel(), self.accelerator.device)
        loss = super().training_step(model, inputs, num_items_in_batch)
        recompute_plan.end_step()
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        elif self._fused_head is not None and model.training and labels is not None:
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = self._fused_head_loss(model, inputs, num_items_in_batch)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, cp_shard, training=training
        )
        return (loss, outputs) if return_outputs else loss

    def _clip_grad_norm(self, model):
        """Over the parameters that were trainable at the first step, the only ones holding a gradient."""
        if self._trainable_parameters is None:
            return super()._clip_grad_norm(model)
        return self.accelerator.clip_grad_norm_(self._trainable_parameters, self.args.max_grad_norm)

    def _uses_selective_recompute(self) -> bool:
        """Single-process only, as the plan's layer choices are rank-local and FSDP2 needs every rank to run a layer
        equally often; and never beside ``gradient_checkpointing_plan: auto``, which spends the same free memory. The
        expert layers' setup enables checkpointing itself and clears the argument, so the model is asked too."""
        return (
            uses_selective_recompute()
            and get_global_world_size() == 1
            and bool(self.args.gradient_checkpointing or getattr(self.model, "is_gradient_checkpointing", False))
            and not any(
                isinstance(callback, GradientCheckpointingPlanCallback) for callback in self.callback_handler.callbacks
            )
        )

    def _resolve_fused_head(self) -> ProjectedModel | None:
        """The backbone and frozen output embedding a training step's loss is computed from under
        ``HALO_SFT_FUSED_HEAD_LOSS``, or None where the model's own forward keeps computing it: any run of more than
        one process, CP and PP, a loss the forward adds terms to or replaces (Liger, a router aux loss, an MTP head, a
        label smoother, ``compute_loss_func``, a ``loss_type`` other than ``nll``, a subclass whose loss reads the
        logits), and a head that trains, carries an
        adapter or a bias, or holds another dtype than the autocast one. Warms the kernel for the head it returns."""
        if not uses_fused_head_loss() or get_global_world_size() != 1:
            return None
        args = self.args
        own_loss = (
            self.parallelism_config.is_cp_mode
            or self._pp_runner is not None
            or args.use_liger_kernel
            or self.aux_loss_enabled
            or self.label_smoother is not None
            or self.compute_loss_func is not None
            or self.LOSS_READS_LOGITS
            or getattr(args, "loss_type", "nll") != "nll"
            or find_mtp_head(self._top_level_model()) is not None
        )
        if own_loss:
            return None
        try:
            projected = self._resolve_projected_model(self._top_level_model())
        except (TypeError, ValueError) as reason:
            logger.info(f"HALO_SFT_FUSED_HEAD_LOSS: the model's forward computes the loss ({reason}).")
            return None
        head = projected.head
        weight = getattr(head.linear, "weight", None)
        autocast_dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else None
        plain_frozen_head = (
            head.tuner is None
            and type(head.linear) is torch.nn.Linear
            and head.linear.bias is None
            and type(weight) is torch.nn.Parameter
            and not weight.requires_grad
            and autocast_dtype in (None, weight.dtype)
        )
        if not plain_frozen_head:
            return None
        warm_head_cross_entropy(weight.device, weight.dtype, head.transform.softcap)
        return projected

    def _fused_head_loss(self, model, inputs, num_items_in_batch) -> tuple[torch.Tensor, FusedHeadLossOutput]:
        """``Trainer.compute_loss``'s loss for a training batch with the next-token cross-entropy taken from the last
        hidden state (``head_cross_entropy``), normalized as that method normalizes the forward's."""
        labels = inputs["labels"]
        forward_inputs = {name: value for name, value in inputs.items() if name != "labels"}
        if self._unwrapped is None or self._unwrapped[0] is not model:
            # Unwrapping walks every module looking for compiled regions.
            self._unwrapped = (model, self.accelerator.unwrap_model(model))
        loss_sum, entropy_sum, correct = self._chunked_forward_redirection(
            model, self._unwrapped[1], self._fused_head_terms, labels=labels, **forward_inputs
        )
        targets = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
        counts_items = self.model_accepts_loss_kwargs and num_items_in_batch is not None
        loss = loss_sum / (num_items_in_batch if counts_items else targets)
        if counts_items and self.args.average_tokens_across_devices:
            loss = loss * (self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu)
        return loss, FusedHeadLossOutput(loss, correct, entropy_sum, targets)

    def _fused_head_terms(self, *, labels: torch.Tensor, **forward_inputs) -> tuple[torch.Tensor, ...]:
        """``(loss sum, entropy sum, correct count)`` over the batch's scored positions; runs inside the wrapper's
        forward."""
        hidden = self._backbone_last_hidden_state(self._fused_head.backbone, **forward_inputs)
        if hidden.shape[:2] != labels.shape:
            raise ValueError(
                f"HALO_SFT_FUSED_HEAD_LOSS scores one position per label, and the backbone returned "
                f"{tuple(hidden.shape[:2])} positions for labels {tuple(labels.shape)} (a prompt-learning adapter "
                f"prepends positions). Set HALO_SFT_FUSED_HEAD_LOSS=0 for this run."
            )
        head = self._fused_head.head
        return head_cross_entropy(
            head.transform.scale_hidden(hidden),
            head.transform.kept_rows(head.linear.weight, None)[0],
            shift_labels_left(labels),
            logit_scale=head.transform.logit_scale,
            softcap=head.transform.softcap,
        )

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
