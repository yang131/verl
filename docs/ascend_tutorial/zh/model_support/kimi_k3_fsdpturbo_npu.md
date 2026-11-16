# Kimi K3 FSDPTurbo NPU 使用指南

本文用于指导在 Ascend A3 上使用 verl + FSDPTurbo + vLLM-Ascend 运行 Kimi K3 多模态 MoE GRPO 训练。适配支持动态批量、训练权重同步和 rollout decode 图模式。

## 版本要求

| software | version |
| --- | --- |
| Python | 3.12.13 |
| PyTorch | 2.10.0（CPU wheel，配合 torch_npu） |
| torch_npu | 2.10.0.post2 |
| CANN | 9.0.1 |
| vLLM | 0.26.0 配套源码及版本元数据 |
| Transformers | 5.10.4 |
| modelopt | 0.46.0 |
| FSDPTurbo | https://gitcode.com/wangdongleix/FSDPTurbo/tree/merge-backend-kimi-k3 |
| verl | https://github.com/wangdongleix/verl/tree/merge-backend-kimi-k3 |
| vLLM-Ascend | https://github.com/wangdongleix/vllm-ascend/tree/merge-backend-kimi-k3 |

请使用满足上述版本要求的 Ascend NPU 环境，并同时准备配套源码、Python 依赖及编译产物。源码版本与算子编译产物需要匹配。

其他运行依赖包括 Ray、Hydra/OmegaConf、TransferQueue、datasets、pyarrow、pandas、NumPy、Pillow、qwen_vl_utils、tensordict、torchdata、accelerate、peft，以及 reward 使用的 mathruler、pylatexenc。其他库的精确版本尚未在本文锁定。不要直接用 verl 的 CUDA extras 覆盖这套 NPU 环境。

## 模型和脚本

| model | 本地权重 | script |
| --- | --- | --- |
| Kimi K3 top16 Geo3K SFT | `/path/to/models/kimi-k3-geo3k-sft` | [run_kimi_k3_fsdpturbo.sh](../../../../../examples/ascend_extras/grpo_trainer/run_kimi_k3_fsdpturbo.sh) |


## 硬件和并行配置

以下为四机全层基线，共 64 张逻辑 NPU：

| nnodes | devices per node | FSDP | CP | EP | expert FSDP | rollout TP | rollout EP | rollout replicas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 16 | 64 | 1 | 16 | 4 | 16 | 16 | 4 |

global prompt batch 为 16，rollout n=4，生成 64 条训练样本，作为四机 bsz=1 的配置示例。开启动态批量后，实际 micro batch 还受序列长度及 token budget 影响，不能仅依据 `ppo_micro_batch_size_per_gpu` 判断实际批量。

## 数据和模型准备

使用已准备好的 Geo3K Parquet 数据：

```bash
export BACKEND_ROOT=/path/to/kimi-k3
export MODEL_PATH=/path/to/models/kimi-k3-geo3k-sft
export TRAIN_FILE=/path/to/datasets/geo3k/train.parquet
export TEST_FILE=/path/to/datasets/geo3k/test.parquet
```

训练脚本会在 `$BACKEND_ROOT/models/fsdpturbo-<权重目录名>` 创建模型副本目录，链接原始权重，并复制 FSDPTurbo 的 modeling 代码。必须通过该准备流程，使实际加载的模型使用本次适配实现；只修改仓库内 modeling、仍直接加载旧模型目录，不能保证算子生效。

## 启动训练

先在所有节点配置相同依赖并加载 CANN 环境。执行前将 `/path/to/...` 和 `<...>` 占位符替换为实际配置。

### 启动 Ray 集群

在主节点执行：

```bash
export MASTER_ADDR="<head-ip>"
export MASTER_PORT=6781
ray start --head --port="$MASTER_PORT" \
  --node-ip-address="$MASTER_ADDR" \
  --resources='{"NPU":16}'
```

在其余三个 worker 节点分别执行：

```bash
export MASTER_ADDR="<head-ip>"
export MASTER_PORT=6781
export NODE_IP="<current-node-ip>"
ray start --address="$MASTER_ADDR:$MASTER_PORT" \
  --node-ip-address="$NODE_IP" \
  --resources='{"NPU":16}'
```

在主节点执行 `ray status --address="$MASTER_ADDR:$MASTER_PORT"`，确认四个节点、共 64 个 NPU 资源已就绪。

### 启动 FSDPTurbo

以下命令仅在主节点执行：

```bash
export BACKEND_ROOT=/path/to/kimi-k3
export MODEL_PATH=/path/to/models/kimi-k3-geo3k-sft
export TRAIN_FILE=/path/to/datasets/geo3k/train.parquet
export TEST_FILE=/path/to/datasets/geo3k/test.parquet
export KIMI_RUN_MODE=multinode
export NNODES=4
export MASTER_ADDR="<head-ip>"
export MASTER_PORT=6781
export RAY_ADDRESS="$MASTER_ADDR:$MASTER_PORT"
export NPUS_PER_NODE=16
export TURBO_EP_SIZE=16
export ROLLOUT_TP=16
export TRAIN_BATCH_SIZE=16
export PPO_MINI_BATCH_SIZE=16
export ROLLOUT_N=4
export MAX_VISUAL_TOKENS=1024
export VERL_VLLM_MULTIMODAL_TOKEN_MARGIN=1024
export VERL_MAX_RESPONSE_LENGTH=2048
export VERL_VLLM_MAX_MODEL_LEN=4096
export VERL_VLLM_MAX_NUM_SEQS=16
export VERL_VLLM_MAX_NUM_BATCHED_TOKENS=4096
export VERL_TOTAL_TRAINING_STEPS=3
export VERL_SAVE_FREQ=-1
export VERL_VLLM_ENFORCE_EAGER=False

bash "$BACKEND_ROOT/verl/examples/ascend_extras/grpo_trainer/run_kimi_k3_fsdpturbo.sh" \
  "++ray_kwargs.ray_init.address=$RAY_ADDRESS" \
  data.max_prompt_length=1024 \
  trainer.balance_batch=True \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.ref.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  '++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=2147483648'
```

这是 prompt=1024、response=2048 的三步训练示例，不保存 checkpoint，也不主动开启 profiling。网络接口默认值与环境有关，迁移时应设置 `HCCL_SOCKET_IFNAME` 和 `GLOO_SOCKET_IFNAME` 为实际互通网卡。


## Kimi K3.1

K3.1 使用 `kimi_k31` 模型类型，并在非 KDA 层增加 DSA 索引器。
不能仅修改 `model_type` 作为 K3 加载。8 层、32 专家随机权重用例及配套
vLLM 0.30.0 的生成、运行步骤见
[Kimi K3.1 用例](../../../../examples/ascend_extras/grpo_trainer/kimi_k31/README.md)。

训练侧依赖 FSDPTurbo 原生 DSA 分支 `feat/kimi-k3-dsa-8p-acceptance`
（`2092008ffe72780a0c3b3aeb3f32f37d13591329`）或兼容版本。
`KimiDSAAttention` 和 `LightningIndexer` 直接从 FSDPTurbo 包加载；verl 的
K3.1 adapter 只处理 R3 路由载荷、图文模型行对齐及 RL 的 indexer 冻结，
不再包含重复 DSA 算子实现或 DSA 专用 FA2 后端注册。

### 图像展开后的 token log-prob 对齐

Kimi K3/K3.1 的稠密 HF/FSDP 路径在模型内部展开图像占位符，verl 的 PPO
输入仍保留原始 token 轴。普通 PPO、old/ref log-prob 路径将已经完成 causal
shift 的目标 token 放到展开后的预测位置，直接计算标量 log-prob，再只对标量
结果做 gather 并恢复原始 jagged token 布局。未对应原始 token 的图像位置使用
占位目标，其结果不会进入 PPO loss；response mask、旧策略/reference log-prob
和 advantage 的接口不变。可选 entropy、sum-pi-squared 也在展开轴计算后按同一
映射恢复。R3 的完整模型行、路由 ID/权重以及模型前向保持原样。

这避免普通 PPO 在 `[B, expanded_T, vocab]` 上做全词表高级索引。
需要完整词表分布的 top-k 蒸馏仍使用原有 logits 对齐路径；fused log-prob
和 Ulysses 的既有多模态限制保持原样。

数值验证已覆盖 CPU tensor-only 用例（log-prob、梯度、可变长度和图像位置），
以及 `[1,8192,163840]` BF16 NPU logits 的回答区间加权 loss 与 logits 梯度：
新旧路径逐元素一致。4 层、16 专家 Top16、单机 8 卡 EP4、固定图像展开 8K
场景已完成 6 步训练；actor forward、reference、actor update 在各 rank 的
首次真实 logits 对照也逐元素一致。上述验证不代表其他形状、蒸馏路径或
长程任务效果与收敛已经验证。

### ref 到 actor 的缓存清理开关

`VERL_REF_TO_ACTOR_EMPTY_CACHE=0`（默认）在 reference 推理结束后保留空闲的
NPU 缓存池；reference 分片仍按原有逻辑移回 CPU，普通 buffer 仍恢复到设备。
设置为 `1` 可恢复该边界原来的 `aggressive_empty_cache(force_sync=True)` 调用。
该开关同时控制 ref 分片移回 CPU 时底层 offload 函数的缓存清理，以及外层
`aggressive_empty_cache`。关闭时仍同步设备以完成异步 D2H，不改变 rollout
切换和其他位置的缓存清理。
单机运行入口 `runtime-multinode/run-kimi-k31.sh` 默认导出此开关为 `0`，
checkpoint 默认 `VERL_SAVE_FREQ=-1`。三步显存对照的两组均显式关闭保存。


### 关闭 R3 时的 packed/TND 路径

`actor_rollout_ref.model.use_remove_padding=True` 使用 packed 输入；Kimi 的多模态适配层显式接收 `cu_seqlens`/`cu_seqlens_cpu`，无 R3 replay 时委托原生 VLM forward 展开图像位置并传递文档边界，DSA/SFA 随之使用 TND。`actor_rollout_ref.actor.use_dynamic_bsz` 控制动态 micro-batch，并非此路径的必要条件。packed R3 replay 仍不支持，保持显式报错。

普通 PPO 的 packed 和 dense 输出分支均使用展开标签、只回收标量 log-prob/entropy/概率平方和的对齐方式，不再为序列对齐索引整份词表 logits。packed 路径保留原始已 shift 的标签、每文档温度与静态尾部 padding，并通过原有公共尾部还原 jagged 文档边界。需要完整词表分布的 top-k 蒸馏仍保留完整 logits 路径。单 micro-batch=1 的三步试跑仅用于性能、显存及 rollout/actor 概率一致性观测，不能替代训练精度或收敛验证。

动态 batch 对比可同时设置 `actor_rollout_ref.actor.use_dynamic_bsz=True`、`actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True` 和 `actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True`，并记录实际 packed 文档数及 token 预算。
