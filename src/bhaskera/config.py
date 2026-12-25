"""
Bhaskera config — single source of truth.
"""
from __future__ import annotations

import os

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Union

import yaml


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class OptimizerConfig:
    backend: str = "default"  # 'default', 'torch', 'plugin'
    class_name: Optional[str] = None
    name: Optional[str] = None
    kwargs: dict = field(default_factory=dict)

@dataclass
class PluginsConfig:
    optimizers: list[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    name: str = "tiiuae/falcon-7b"
    dtype: str = "bfloat16"
    attn_impl: Optional[str] = None
    trust_remote_code: bool = False
    # auto: Liger only where Bhaskera's fused linear-CE head cannot be used
    # (and a GPU is present); true / false force it on / off.
    use_liger_kernel: Union[bool, str] = "auto"
    quantization: str = "none"
    # Compute CE from hidden states chunk-wise instead of materialising
    # [B, T, vocab] logits (models/fused_ce.py). Auto-skips heads whose
    # logits are post-processed (softcapping, logit scaling).
    fused_linear_ce: bool = True

@dataclass
class LoraConfig:
    enabled: bool = False
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["auto"])
    include_experts: bool = False
    freeze_router: bool = True
    modules_to_save: list[str] = field(default_factory=list)


@dataclass
class MoEConfig:
    aux_loss_weight: float = 0.01
    # ST-MoE router z-loss: weight x mean(logsumexp(router_logits)^2). Off by
    # default (0.001 is the value commonly used to stabilise large routers).
    router_z_loss_weight: float = 0.0
    # Full fine-tuning: freeze the router modules introspection found.
    # LoRA runs use lora.freeze_router instead (default on).
    freeze_router: bool = False
    log_expert_utilization: bool = True
    log_every_n_steps: int = 10
    # Expert execution (models/moe_fused.py):
    #   auto       grouped GEMM on sm90+/bf16, else sorted per-expert matmuls
    #   grouped_mm force torch._grouped_mm (falls back if unsupported)
    #   loop       sorted per-expert matmuls (one host sync per block)
    #   native     leave the model's own MoE forward untouched
    expert_backend: str = "auto"
    # "float32" computes nn.Linear router logits in fp32 (Megatron's
    # moe_router_dtype); "auto" keeps the model's own router precision.
    router_dtype: str = "auto"


@dataclass
class VLLMConfig:
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    enable_prefix_caching: bool = True
    kv_cache_dtype: str = "auto"          # "fp8" halves KV memory on H100
    enforce_eager: bool = False           # True disables CUDA graphs (debugging)
    # Any other vllm.LLM(...) argument, passed through verbatim
    # (speculative_config, quantization, max_num_seqs, ...).
    engine_kwargs: dict = field(default_factory=dict)


@dataclass
class InferenceConfig:
    backend: str = "auto"                 # auto (vLLM if available, else HF) | vllm | hf
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 50                       # <= 0 disables
    do_sample: bool = True                # false → greedy
    repetition_penalty: float = 1.0
    stop: list = field(default_factory=list)
    seed: Optional[int] = None
    chat_template: bool = True            # wrap string prompts with the tokenizer's template
    system_prompt: Optional[str] = None
    batch_size: int = 8                   # HF backend micro-batch (vLLM schedules itself)
    device: str = "auto"                  # HF backend: auto (all GPUs) | cuda:N | cpu | mps
    vllm: VLLMConfig = field(default_factory=VLLMConfig)


@dataclass
class ValidationConfig:
    dataset: str = "validation"
    every_n_steps: int = 500
    every_n_epochs: int = 1
    metrics: list[str] = field(default_factory=lambda: ["loss", "perplexity"])

@dataclass
class BenchmarksConfig:
    every_n_steps: int = 2000
    every_n_epochs: int = 1
    tasks: list[str] = field(default_factory=list)

@dataclass
class EvaluationConfig:
    enabled: bool = False
    offload_optimizer: bool = True
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    benchmarks: BenchmarksConfig = field(default_factory=BenchmarksConfig)


@dataclass
class DataConfig:
    name: str = "ultrachat"
    seq_len: int = 2048
    num_workers: int = 4

    is_cpt: bool = False  # Continual Pre-Training continuous packing flag

    # ── Phase 1: persistent-cache plumbing ─────────────────────────────────
    tokenized_path: Optional[str] = None
    cache_dir: Optional[str] = "~/.cache/bhaskera/tokenized"
    overwrite_cache: bool = False
    tokenize_batch_size: int = 128
    tokenize_compression: str = "snappy"     # snappy | zstd | none
    prefetch_batches: int = 2
    local_shuffle_buffer_multiplier: int = 10

    pack_sequences: bool = False
    train_on_inputs: Optional[bool] = None   # None=auto (True for CPT, False for SFT)

    # ── Phase 2: chat-format / local-files plumbing ────────────────────────
    format: Optional[str] = None
    format_options: dict = field(default_factory=dict)
    path: Optional[str] = None        # single-source shorthand (used as train)
    train_path: Optional[str] = None
    val_path: Optional[str] = None
    val_tokenized_path: Optional[str] = None


@dataclass
class FSDPConfig:
    sharding_strategy: str = "FULL_SHARD"
    transformer_layer_cls: list[str] = field(default_factory=list)
    param_dtype: str = "bfloat16"
    # Gradient reduce-scatter dtype. float32 is what every published benchmark
    # used (dense and MoE); "auto" = float32 for MoE, param_dtype otherwise.
    reduce_dtype: str = "float32"
    buffer_dtype: str = "bfloat16"
    activation_checkpointing: bool = True
    # Parameters, gradients and optimizer state live in host memory; each
    # layer is copied to the GPU for its forward / backward, and the
    # optimizer step runs on the CPU. For models whose sharded state does not
    # fit in GPU memory; much slower than keeping it on the GPU.
    cpu_offload: bool = False
    # HYBRID_SHARD / HYBRID_SHARD_ZERO2: shard within groups of this many
    # GPUs, replicate across groups (0 = GPUs per node).
    hybrid_shard_size: int = 0
    # Refused at wrap time when per-expert loops remain: FSDP2 all-gathers a
    # unit when called, and ranks routing to different experts would issue
    # different all-gathers. No effect with fused experts (no per-expert modules).
    shard_experts_individually: bool = False


@dataclass
class DDPConfig:
    find_unused_parameters: bool = False
    gradient_as_bucket_view: bool = True
    broadcast_buffers: bool = False
    activation_checkpointing: bool = False
    static_graph: bool = False


@dataclass
class DistributedConfig:
    strategy: str = "fsdp"
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    ddp: DDPConfig = field(default_factory=DDPConfig)


@dataclass
class TrainingConfig:
    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.01
    max_steps: int = 1000
    num_epochs: int = 1
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    seed: int = 42
    deterministic: bool = False

    grad_clip: Optional[float] = 1.0          # Phase 1: used by no_sync loop
    max_grad_skip_steps: int = 100
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)


@dataclass
class CheckpointConfig:
    enabled: bool = True
    save_dir: str = "./checkpoints"
    save_interval: int = 1
    save_interval_unit: str = "epoch"
    keep_last_n: int = 2
    # Write a servable HF model dir (bhaskera.serving.export_hf) when
    # training finishes: LoRA merged, MoE experts un-fused, source names.
    export_hf: bool = False
    export_hf_dir: Optional[str] = None      # default: <save_dir>/hf_final


@dataclass
class LoggingConfig:
    tracker: Optional[Union[str, list]] = None
    project: str = "bhaskera"
    run_name: str = "run"
    mlflow_tracking_uri: Optional[str] = None
    log_gpu_every_n_steps: int = 10
    # ray.train.report() is a collective across all workers and the Train
    # controller (~1 s each on Ray 2.5x+). Calling it every optimizer step
    # stalled training for longer than the step itself, so the Ray tracker
    # reports every N steps; evaluation/benchmark metrics always go through.
    ray_report_every_n_steps: int = 50
    tags: list[str] = field(default_factory=list)
    group: Optional[str] = None


# ── Monitoring sub-configs ────────────────────────────────────────────────

@dataclass
class MetricsConfig:
    enabled: bool = True
    system_every_n_steps: int = 10
    cuda_every_n_steps: int = 10
    gpu: bool = True
    cpu: bool = True
    cuda_memory: bool = True
    throughput: bool = True
    throughput_window: int = 50
    throughput_warmup: int = 5

@dataclass
class MonitoringConfig:
    dashboard:           bool          = True
    dashboard_host:      str           = "0.0.0.0"
    dashboard_port:      int           = 8265
    metrics_export_port: int           = 8080
    metrics:             MetricsConfig = field(default_factory=MetricsConfig)


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    model: ModelConfig            = field(default_factory=ModelConfig)
    data: DataConfig              = field(default_factory=DataConfig)
    lora: LoraConfig              = field(default_factory=LoraConfig)
    moe: MoEConfig                = field(default_factory=MoEConfig)
    training: TrainingConfig      = field(default_factory=TrainingConfig)
    checkpoint: CheckpointConfig  = field(default_factory=CheckpointConfig)
    logging: LoggingConfig        = field(default_factory=LoggingConfig)
    inference: InferenceConfig    = field(default_factory=InferenceConfig)
    evaluation: EvaluationConfig  = field(default_factory=EvaluationConfig)
    monitoring: MonitoringConfig  = field(default_factory=MonitoringConfig)
    plugins: PluginsConfig        = field(default_factory=PluginsConfig)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return _dict_to_config(d or {})


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _get(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is default:
            return default
    return d


def _dict_to_config(raw: dict) -> Config:
    fsdp_raw    = _get(raw, "training", "distributed", "fsdp", default={}) or {}
    ddp_raw     = _get(raw, "training", "distributed", "ddp",  default={}) or {}
    dist_raw    = _get(raw, "training", "distributed", default={}) or {}
    opt_raw     = _get(raw, "training", "optimizer",   default={}) or {}
    train_raw   = _get(raw, "training", default={}) or {}
    log_raw     = _get(raw, "logging",  default={}) or {}
    ckpt_raw    = _get(raw, "checkpoint", default={}) or {}
    model_raw   = _get(raw, "model",    default={}) or {}
    data_raw    = _get(raw, "data",     default={}) or {}
    lora_raw    = _get(raw, "lora",     default={}) or {}
    moe_raw     = _get(raw, "moe",      default={}) or {}
    infer_raw   = _get(raw, "inference", default={}) or {}
    vllm_raw    = _get(raw, "inference", "vllm", default={}) or {}
    eval_raw    = _get(raw, "evaluation", default={}) or {}
    val_raw     = _get(raw, "evaluation", "validation", default={}) or {}
    bench_raw   = _get(raw, "evaluation", "benchmarks", default={}) or {}

    mon_raw     = _get(raw, "monitoring", default={}) or {}
    metrics_raw = _get(raw, "monitoring", "metrics",    default={}) or {}

    plugins_raw = _get(raw, "plugins", default={}) or {}

    return Config(
        plugins=PluginsConfig(
            optimizers=list(plugins_raw.get("optimizers", []))
        ),
        model=ModelConfig(
            name=model_raw.get("name", "tiiuae/falcon-7b"),
            dtype=model_raw.get("dtype", "bfloat16"),
            attn_impl=model_raw.get("attn_impl"),
            trust_remote_code=model_raw.get("trust_remote_code", False),
            use_liger_kernel=_liger_mode(model_raw.get("use_liger_kernel", "auto")),
            quantization=str(model_raw.get("quantization", "none")),
            fused_linear_ce=bool(model_raw.get("fused_linear_ce", True)),
        ),
        data=DataConfig(
            name=data_raw.get("name", "ultrachat"),
            seq_len=int(data_raw.get("seq_len", 2048)),
            num_workers=int(data_raw.get("num_workers", 4)),
            is_cpt=bool(data_raw.get("is_cpt", False)),

            tokenized_path=data_raw.get("tokenized_path"),
            cache_dir=data_raw.get("cache_dir", "~/.cache/bhaskera/tokenized"),
            overwrite_cache=bool(data_raw.get("overwrite_cache", False)),
            tokenize_batch_size=int(data_raw.get("tokenize_batch_size", 128)),
            tokenize_compression=str(data_raw.get("tokenize_compression", "snappy")),
            prefetch_batches=int(data_raw.get("prefetch_batches", 2)),
            local_shuffle_buffer_multiplier=int(
                data_raw.get("local_shuffle_buffer_multiplier", 10)
            ),
            pack_sequences=bool(data_raw.get("pack_sequences", False)),
            train_on_inputs=data_raw.get("train_on_inputs"),

            format=data_raw.get("format"),
            format_options=dict(data_raw.get("format_options", {}) or {}),
            path=data_raw.get("path"),
            train_path=data_raw.get("train_path"),
            val_path=data_raw.get("val_path"),
            val_tokenized_path=data_raw.get("val_tokenized_path"),
        ),
        lora=LoraConfig(
            enabled=bool(lora_raw.get("enabled", False)),
            r=int(lora_raw.get("r", 16)),
            alpha=int(lora_raw.get("alpha", 32)),
            dropout=float(lora_raw.get("dropout", 0.05)),
            target_modules=list(lora_raw.get("target_modules", ["auto"])),
            include_experts=bool(lora_raw.get("include_experts", False)),
            freeze_router=bool(lora_raw.get("freeze_router", True)),
            modules_to_save=list(lora_raw.get("modules_to_save", [])),
        ),
        moe=MoEConfig(
            aux_loss_weight=float(moe_raw.get("aux_loss_weight", 0.01)),
            router_z_loss_weight=float(moe_raw.get("router_z_loss_weight", 0.0)),
            freeze_router=bool(moe_raw.get("freeze_router", False)),
            log_expert_utilization=bool(moe_raw.get("log_expert_utilization", True)),
            log_every_n_steps=int(moe_raw.get("log_every_n_steps", 10)),
            expert_backend=str(moe_raw.get("expert_backend", "auto")),
            router_dtype=str(moe_raw.get("router_dtype", "auto")),
        ),
        training=TrainingConfig(
            batch_size=int(train_raw.get("batch_size", 2)),
            grad_accum=int(train_raw.get("grad_accum", 4)),
            lr=float(train_raw.get("lr", 2e-4)),
            weight_decay=float(train_raw.get("weight_decay", 0.01)),
            max_steps=int(train_raw.get("max_steps", 1000)),
            num_epochs=int(train_raw.get("num_epochs", 1)),
            warmup_steps=int(train_raw.get("warmup_steps", 100)),
            max_grad_norm=float(train_raw.get("max_grad_norm", 1.0)),
            seed=int(train_raw.get("seed", 42)),
            deterministic=bool(train_raw.get("deterministic", False)),
            grad_clip=train_raw.get("grad_clip", 1.0),
            max_grad_skip_steps=int(train_raw.get("max_grad_skip_steps", 100)),
            optimizer=OptimizerConfig(
                backend=str(opt_raw.get("backend", "default")),
                class_name=opt_raw.get("class_name"),
                name=opt_raw.get("name"),
                kwargs=dict(opt_raw.get("kwargs", {})),
            ),
            distributed=DistributedConfig(
                strategy=str(dist_raw.get("strategy", "fsdp")),
                fsdp=FSDPConfig(
                    sharding_strategy=fsdp_raw.get("sharding_strategy", "FULL_SHARD"),
                    transformer_layer_cls=list(fsdp_raw.get("transformer_layer_cls", [])),
                    param_dtype=fsdp_raw.get("param_dtype", "bfloat16"),
                    reduce_dtype=fsdp_raw.get("reduce_dtype", "float32"),
                    buffer_dtype=fsdp_raw.get("buffer_dtype", "bfloat16"),
                    activation_checkpointing=bool(fsdp_raw.get("activation_checkpointing", True)),
                    cpu_offload=bool(fsdp_raw.get("cpu_offload", False)),
                    hybrid_shard_size=int(fsdp_raw.get("hybrid_shard_size", 0)),
                    shard_experts_individually=bool(
                        fsdp_raw.get("shard_experts_individually", False)
                    ),
                ),
                ddp=DDPConfig(
                    find_unused_parameters=bool(ddp_raw.get("find_unused_parameters", False)),
                    gradient_as_bucket_view=bool(ddp_raw.get("gradient_as_bucket_view", True)),
                    broadcast_buffers=bool(ddp_raw.get("broadcast_buffers", False)),
                    activation_checkpointing=bool(ddp_raw.get("activation_checkpointing", False)),
                    static_graph=bool(ddp_raw.get("static_graph", False)),
                ),
            ),
        ),
        checkpoint=CheckpointConfig(
            enabled=bool(ckpt_raw.get("enabled", True)),
            save_dir=str(ckpt_raw.get("save_dir", "./checkpoints")),
            save_interval=int(ckpt_raw.get("save_interval", 1)),
            save_interval_unit=str(ckpt_raw.get("save_interval_unit", "epoch")).lower(),
            keep_last_n=int(ckpt_raw.get("keep_last_n", 2)),
            export_hf=bool(ckpt_raw.get("export_hf", False)),
            export_hf_dir=ckpt_raw.get("export_hf_dir"),
        ),
        logging=LoggingConfig(
            tracker=log_raw.get("tracker"),
            project=str(log_raw.get("project", "bhaskera")),
            run_name=str(log_raw.get("run_name", "run")),
            mlflow_tracking_uri=log_raw.get("mlflow_tracking_uri"),
            log_gpu_every_n_steps=int(log_raw.get("log_gpu_every_n_steps", 10)),
            ray_report_every_n_steps=int(log_raw.get("ray_report_every_n_steps", 50)),
            tags=list(log_raw.get("tags", []) or []),
            group=log_raw.get("group"),
        ),
        inference=InferenceConfig(
            backend=str(infer_raw.get("backend", "auto")),
            max_new_tokens=int(infer_raw.get("max_new_tokens", 512)),
            temperature=float(infer_raw.get("temperature", 1.0)),
            top_p=float(infer_raw.get("top_p", 0.9)),
            top_k=int(infer_raw.get("top_k", 50)),
            do_sample=bool(infer_raw.get("do_sample", True)),
            repetition_penalty=float(infer_raw.get("repetition_penalty", 1.0)),
            stop=list(infer_raw.get("stop", []) or []),
            seed=(None if infer_raw.get("seed") is None else int(infer_raw["seed"])),
            chat_template=bool(infer_raw.get("chat_template", True)),
            system_prompt=infer_raw.get("system_prompt"),
            batch_size=int(infer_raw.get("batch_size", 8)),
            device=str(infer_raw.get("device", "auto")),
            vllm=VLLMConfig(
                tensor_parallel_size=int(vllm_raw.get("tensor_parallel_size", 1)),
                gpu_memory_utilization=float(vllm_raw.get("gpu_memory_utilization", 0.9)),
                max_model_len=(None if vllm_raw.get("max_model_len") is None
                               else int(vllm_raw["max_model_len"])),
                enable_prefix_caching=bool(vllm_raw.get("enable_prefix_caching", True)),
                kv_cache_dtype=str(vllm_raw.get("kv_cache_dtype", "auto")),
                enforce_eager=bool(vllm_raw.get("enforce_eager", False)),
                engine_kwargs=dict(vllm_raw.get("engine_kwargs", {}) or {}),
            ),
        ),
        evaluation=EvaluationConfig(
            enabled=bool(eval_raw.get("enabled", False)),
            offload_optimizer=bool(eval_raw.get("offload_optimizer", True)),
            validation=ValidationConfig(
                dataset=str(val_raw.get("dataset", "validation")),
                every_n_steps=int(val_raw.get("every_n_steps", 500)),
                every_n_epochs=int(val_raw.get("every_n_epochs", 1)),
                metrics=list(val_raw.get("metrics", ["loss", "perplexity"])),
            ),
            benchmarks=BenchmarksConfig(
                every_n_steps=int(bench_raw.get("every_n_steps", 2000)),
                every_n_epochs=int(bench_raw.get("every_n_epochs", 1)),
                tasks=list(bench_raw.get("tasks", [])),
            )
        ),
        monitoring=MonitoringConfig(
            dashboard=bool(mon_raw.get("dashboard", True)),
            dashboard_host=str(mon_raw.get("dashboard_host", "0.0.0.0")),
            dashboard_port=int(mon_raw.get("dashboard_port", 8265)),
            metrics_export_port=int(mon_raw.get("metrics_export_port", 8080)),
            metrics=MetricsConfig(
                enabled=bool(metrics_raw.get("enabled", True)),
                system_every_n_steps=int(metrics_raw.get("system_every_n_steps", 10)),
                cuda_every_n_steps=int(metrics_raw.get("cuda_every_n_steps", 10)),
                gpu=bool(metrics_raw.get("gpu", True)),
                cpu=bool(metrics_raw.get("cpu", True)),
                cuda_memory=bool(metrics_raw.get("cuda_memory", True)),
                throughput=bool(metrics_raw.get("throughput", True)),
                throughput_window=int(metrics_raw.get("throughput_window", 50)),
                throughput_warmup=int(metrics_raw.get("throughput_warmup", 5)),
            ),
        ),
    )

def _absolutize_paths(cfg: Config) -> Config:
    """
    Resolve relative filesystem paths against the directory the command runs
    in. Ray Train workers start in their own per-run directory, so a relative
    ``checkpoint.save_dir`` or ``data.tokenized_path`` would otherwise point
    somewhere else on the workers. ``model.name`` is resolved only when it is
    an existing local directory (Hub ids are left alone); URIs are untouched.
    """
    def fix(v: Optional[str]) -> Optional[str]:
        if not v or "://" in v or os.path.isabs(v):
            return v
        return os.path.abspath(os.path.expanduser(v))

    d = cfg.data
    for key in ("path", "train_path", "val_path", "tokenized_path", "val_tokenized_path", "cache_dir"):
        setattr(d, key, fix(getattr(d, key)))
    cfg.checkpoint.save_dir = fix(cfg.checkpoint.save_dir)
    cfg.checkpoint.export_hf_dir = fix(cfg.checkpoint.export_hf_dir)
    name = cfg.model.name
    if name and not os.path.isabs(name) and os.path.isdir(os.path.expanduser(name)):
        cfg.model.name = os.path.abspath(os.path.expanduser(name))
    return cfg


def _liger_mode(v) -> Union[bool, str]:
    """model.use_liger_kernel: true | false | auto (YAML booleans or strings)."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "yes", "on", "1"):
        return True
    if s in ("false", "no", "off", "0"):
        return False
    if s == "auto":
        return "auto"
    raise ValueError(f"model.use_liger_kernel must be true, false or auto (got {v!r})")


_FSDP_STRATEGIES = ("FULL_SHARD", "ZERO3", "SHARD_GRAD_OP", "ZERO2",
                    "HYBRID_SHARD", "HYBRID_SHARD_ZERO2")
_EXPERT_BACKENDS = ("auto", "grouped_mm", "loop", "native")
_PRECISIONS = ("bfloat16", "float32", "auto")


class ConfigError(ValueError):
    """A configuration that Bhaskera cannot run as written."""


def validate_config(cfg: "Config") -> None:
    """
    Cross-field checks, run once on the driver before any Ray worker starts.

    Rejects what the runtime does not implement instead of silently doing
    something else. Raises ConfigError listing every problem found.
    """
    errs: list[str] = []
    t, d, m = cfg.training, cfg.data, cfg.model
    dist = t.distributed
    strategy = str(dist.strategy).lower()

    if strategy not in ("fsdp", "ddp"):
        errs.append(f"training.distributed.strategy={dist.strategy!r}: use fsdp or ddp")
    if str(m.dtype) not in _PRECISIONS:
        errs.append(f"model.dtype={m.dtype!r}: training supports bfloat16 or float32"
                    + (" (float16 needs loss scaling, which Bhaskera does not implement; "
                       "use bfloat16)" if str(m.dtype) == "float16" else ""))
    if strategy == "fsdp":
        f = dist.fsdp
        if str(f.sharding_strategy).upper() not in _FSDP_STRATEGIES:
            errs.append(f"training.distributed.fsdp.sharding_strategy={f.sharding_strategy!r}: "
                        f"use one of {list(_FSDP_STRATEGIES)}")
        if int(f.hybrid_shard_size) < 0:
            errs.append(f"training.distributed.fsdp.hybrid_shard_size must be >= 0 (0 = GPUs per "
                        f"node), got {f.hybrid_shard_size}")
        for key in ("param_dtype", "reduce_dtype", "buffer_dtype"):
            v = str(getattr(f, key))
            if v not in _PRECISIONS:
                errs.append(f"training.distributed.fsdp.{key}={v!r}: use bfloat16, float32 or auto"
                            + (" (float16 needs loss scaling, not implemented)" if v == "float16" else ""))
        if str(m.quantization).lower() == "qlora":
            errs.append("model.quantization: qlora needs training.distributed.strategy: ddp "
                        "(FSDP2 cannot shard 4-bit weights)")
    if str(m.quantization).lower() == "qlora" and not cfg.lora.enabled:
        errs.append("model.quantization: qlora trains adapters only: set lora.enabled: true")

    for key in ("batch_size", "grad_accum", "max_steps", "num_epochs"):
        if int(getattr(t, key)) < 1:
            errs.append(f"training.{key} must be >= 1 (got {getattr(t, key)})")
    if int(t.warmup_steps) < 0:
        errs.append("training.warmup_steps must be >= 0")
    elif int(t.warmup_steps) > int(t.max_steps) >= 1:
        errs.append(f"training.warmup_steps ({t.warmup_steps}) > training.max_steps ({t.max_steps}): "
                    "the learning rate would never reach training.lr. Lower warmup_steps.")
    if int(t.max_grad_skip_steps) < 1:
        errs.append("training.max_grad_skip_steps must be >= 1")

    if d.is_cpt and d.pack_sequences:
        errs.append("data.is_cpt and data.pack_sequences are both set: CPT already joins text into "
                    "full rows; pack_sequences is for SFT conversations. Keep one.")
    if d.name in ("local", "local_cpt") and not (d.tokenized_path or d.path or d.train_path):
        errs.append(f"data.name: {d.name} needs data.train_path (or data.path) or data.tokenized_path")

    if str(cfg.moe.expert_backend).lower() not in _EXPERT_BACKENDS:
        errs.append(f"moe.expert_backend={cfg.moe.expert_backend!r}: use one of {list(_EXPERT_BACKENDS)}")
    if cfg.moe.router_z_loss_weight < 0 or cfg.moe.aux_loss_weight < 0:
        errs.append("moe.aux_loss_weight and moe.router_z_loss_weight must be >= 0")

    ck = cfg.checkpoint
    if str(ck.save_interval_unit) not in ("steps", "epoch"):
        errs.append(f"checkpoint.save_interval_unit={ck.save_interval_unit!r}: use steps or epoch")
    if int(ck.save_interval) < 1 or int(ck.keep_last_n) < 0:
        errs.append("checkpoint.save_interval must be >= 1 and checkpoint.keep_last_n >= 0")

    if errs:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errs))


def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return _absolutize_paths(_dict_to_config(raw))
