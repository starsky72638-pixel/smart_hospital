# 离线无网机房打包与 4-bit 量化方案

> ⚠️ **本文是「选型论证稿」，保留作为决策依据。**
> **权威操作手册（含全部实测数据、9 个已修缺陷、验收清单）请见：**
> 👉 **`docs/微调数据集构建报告与离线机房迁移SOP.md`**
>
> 两者口径以 SOP 为准。本文中「远端入口 `remote_train.sh`」的表述已过时——
> 权威入口已收敛为 **`train.sh`**（`remote_train.sh` 仅作兼容转发）。

> 配套产物：`train.sh`（权威训练总入口）、`scripts/remote_train.sh`（兼容转发）、
> `scripts/pack_offline_bundle.py`（联网机打包）、`configs/train_lora_qwen25vl7b.sh`（训练参数）、
> `configs/export_4bit_awq.sh`（4-bit 量化）、`offline_pack/requirements-train.txt`（依赖声明）。
> 基座：`Qwen/Qwen2.5-VL-7B-Instruct`；训练硬件：外部无网服务器（40GB / 80GB 显存）。

---

## 1. 选型结论：ms-swift（首选），LLaMA-Factory（备选）

| 维度 | **ms-swift** | LLaMA-Factory | 对本项目的权重 |
|---|---|---|---|
| Qwen2.5-VL 支持 | 官方主线模型，`--model_type qwen2_5_vl` + `--template qwen2_5_vl`，与 Qwen 团队同源维护 | 支持（`template=qwen`/`qwen_vl`），依赖社区适配 | **高** |
| 训练→合并→**量化**是否同一套 CLI | ✅ `swift sft` → `swift export --merge_lora` → `swift export --quant_bits 4 --quant_method awq/gptq`，量化校准集用 `--quant_dataset` 指定 | ✅ `llamafactory-cli train` → `export`，合并内置；**AWQ/GPTQ 量化需另接 autoawq/optimum 脚本** | **决定性** |
| 多模态 LoRA 作用域 | 自动只作用 LLM 层，ViT 原样（可 `--freeze_vit true` 显式冻结） | 同样支持，需在配置里显式声明 `freeze_vision_tower` | 中 |
| 混合图文 + 纯文本**多任务同训** | 原生支持一条 `--dataset` 里混纯文本与图文样本（不同样本各自带 `images` 字段） | 支持，但纯文本与多模态样本混排时模板选择更易踩坑 | **高** |
| 显存占用（7B LoRA） | 官方标称最低 9GB（QLoRA）；实测 bf16 LoRA + 冻结 ViT 在 24GB 可跑 bs=1 | 官方文档口径 24GB 可全参微调（fp16）；LoRA 更低 | 中 |
| 离线可打包性 | 纯 Python wheel，`pip download` 即可锁全量依赖；可选依赖清晰 | 纯 Python wheel，`pip install -e ".[torch,metrics]"`，但 `-e` 源码安装对离线包不友好（需带源码目录） | **高** |
| GGUF 导出（Ollama 部署路径） | 需走 llama.cpp 转换脚本（与 LLaMA-Factory 一致） | 同左 | 低（两边等价） |

**结论**：选 **ms-swift** 作为唯一训练框架。决定因素有三条，且都直接命中本项目的硬约束：

1. **训练—合并—4-bit 量化三步同一套 CLI**，`swift export` 直接出 AWQ/GPTQ 产物，无需额外的
   autoawq 手写脚本，离线机房的步骤面最小（少一个环节 = 少一类离线依赖缺失风险）。
2. **多任务混合格式天然适配**：本项目的混合集把「主诉分诊（纯文本）」「专科问诊（纯文本）」
   「图像判读（图文）」放在同一个 jsonl 里，ms-swift 对同批数据中异质样本的处理更稳。
3. **离线安装干净**：wheel 化安装，不需要 `pip install -e` 挂源码目录。

LLaMA-Factory 作为备选保留（仅当远端镜像已预装它时降级使用），量化环节需补 `autoawq` 手写脚本，
离线依赖面更大。

> ⚠️ 落地前必做的一次核验：不同 ms-swift 版本 LoRA 开关名不同（新版本 `--train_type lora`，
> 旧版本 `--tuner_type lora`）。`configs/train_lora_qwen25vl7b.sh` 已内置自动探测
> （`swift sft --help | grep -- --train_type`），无需人工改脚本。

---

## 2. 离线包清单（打什么、多大、为什么要）

`pack_offline_bundle.py` 产出的 `bundle/` 结构：

| 项 | 路径 | 预估体积 | 说明 |
|---|---|---|---|
| 基座权重 | `model/Qwen2.5-VL-7B-Instruct/` | ≈ 16.6 GB | safetensors + config + tokenizer + preprocessor_config；**必须整目录**，多模态缺 `preprocessor_config.json` 会直接报错 |
| 离线 wheel | `wheels/` | ≈ 3.5–5 GB | linux x86_64 / cp310 全量 wheel（torch cu121 占大头） |
| 精确锁版本 | `wheels.lock.txt` | < 10 KB | 由下载到的 wheel 文件名反解，避免手写版本号 |
| 训练代码 | `code/scripts`、`code/configs` | < 100 KB | 三个脚本 + 训练配置 |
| SFT 数据 | `datasets/sft/**` | ≈ 30–60 MB | `triage|consult|vision|mix` 的 train/val/test jsonl |
| 图像 | `datasets/images/**` | ≈ 0.3–0.6 GB | 四专科抽样图（vision 任务按相对路径引用） |
| 可追溯元数据 | `meta/` | ≈ 1 MB | 去污染报告、图像清单、SFT 报告、下载报告 |
| 校验与信息 | `MANIFEST.sha256`、`BUNDLE_INFO.json` | 小 | 全量 sha256，落盘后可离线核对完整性 |
| 远端脚本 | `install_offline.sh`、`remote_train.sh` | 小 | `chmod 755` |

**合计约 20–22 GB**（`tar -czf` 后约 18–20 GB，模型权重已是压缩态，收益不大，可直接 `scp -r`）。

### 打包命令（联网机）

> 📌 **实测提醒（本轮补充）**：`hf-mirror.com` 实测单流仅 **≈105 KB/s** 且大文件会长时间停在 0 字节
> （16.6GB 需 ≈44 小时）。`pack_offline_bundle.py` 现已默认走 **ModelScope 通道（实测 ≈4.87 MB/s，快 46 倍）**，
> 详见 SOP §7.2。bundle 体积较大时请用 `--out` 指向剩余空间充足的盘。

```bash
cd backend/app/fine_tuning
# 0) 先看计划，不联网
python scripts/pack_offline_bundle.py --dry-run

# 1) 分步打包（便于断点续传；模型下载支持字节级 Range 续传）
python scripts/pack_offline_bundle.py --out <目标目录> --model-only   # ≈16.6GB，ModelScope 通道
python scripts/pack_offline_bundle.py --out <目标目录> --wheels-only  # pip download 交叉平台 wheel
python scripts/pack_offline_bundle.py --out <目标目录> --payload-only # 代码 + 数据集 + 脚本 + 校验和

# 2) 可选：把 llama.cpp 源码放进包（若要走 GGUF/Ollama 路径）
git clone --depth 1 https://github.com/ggml-org/llama.cpp \
    <目标目录>/source/llama.cpp

# 3) 校验 + 传输
python scripts/pack_offline_bundle.py --out <目标目录> --verify
scp -r <目标目录> user@server:/data/finetune/
```

### 远端一键启动（无网机房）

```bash
ssh user@server
cd /data/finetune/<bundle>
bash install_offline.sh                 # 纯离线装环境（--no-index --find-links=wheels）
source .venv/bin/activate
bash train.sh --stage precheck          # 预检：swift/基座/数据集/配置/图像路径/GPU
bash train.sh --stage all               # 训练 → 合并 → AWQ 4-bit（可加 --smoke 先冒烟 20 步）
```

`train.sh` 内置三重防误：离线环境变量硬置（`HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`
/ `WANDB_DISABLED=true`）、基座与数据集存在性校验、**图像路径可解析性抽检**、日志落 `logs/` 并带时间戳。

---

## 3. 4-bit 量化：三条路径与显存测算

### 3.1 量化路径对比

| 路径 | 命令 | 产物 | 目标运行时 | 适用场景 |
|---|---|---|---|---|
| **AWQ 4-bit** | `swift export --quant_bits 4 --quant_method awq --quant_dataset <纯文本校准集>` | `outputs/awq4bit_*/` | vLLM / LMDeploy | 机房内网服务化、需要高并发批量判读 |
| **GPTQ 4-bit** | `swift export --quant_bits 4 --quant_method gptq --quant_dataset <校准集>` | 同上 | vLLM / GPTQ 生态 | AWQ 抖动大时的备选 |
| **GGUF Q4_K_M** | `convert_hf_to_gguf.py` + `llama-quantize ... Q4_K_M` | `*.gguf` + `mmproj` | **Ollama** | 本项目**本地 6GB 显存**的边缘部署路径 |

**关键事实**：三条路径都**只量化 LLM 部分**，视觉编码器（ViT，≈0.675B 参数）保持 bf16/fp16，
因此 4-bit 的显存收益不是「7B÷4」，而是「LLM 部分 ÷4」——这是 6GB 部署测算的分母。

### 3.2 6GB 显存可行性测算（量化后）

| 组成 | bf16 全量 | AWQ 4-bit | GGUF Q4_K_M |
|---|---|---|---|
| LLM 权重（≈7.0B） | ≈14.0 GB | ≈3.9 GB | ≈4.1 GB |
| ViT（≈0.675B，不量化） | ≈1.35 GB | ≈1.35 GB | ≈1.35 GB |
| KV cache（ctx=2048, GQA-4） | ≈0.12 GB | ≈0.12 GB | ≈0.12 GB |
| 激活/临时缓冲 | ≈0.6–1.0 GB | ≈0.5–1.0 GB | ≈0.5–1.0 GB |
| **合计（图像输入 max_pixels≈1M）** | ≈16.1 GB | **≈5.9–6.4 GB** | **≈6.1–6.6 GB** |

**结论（必须说清）**：4-bit 后 7B 多模态模型仍在 **6GB 临界线上**，属于「能加载、容易 OOM」区间：

- 把 `MAX_PIXELS` 从 1,003,520 降到 `448×448 ≈ 200,704`（视觉 token 从 ≈1300 降到 ≈256），
  激活峰值可再降 0.3–0.5GB，6GB 卡**勉强可跑单张图 + 短上下文**；
- 稳定运行建议 **8GB（如 RTX 3070/4060Ti 8G）起步**；
- 本机当前已在 Ollama 上部署 `qwen2.5vl:3b`（约 2GB Q4 量级），**6GB 卡上的主推仍是 3B**，
  7B-4bit 作为「精度优先、单图低分辨率」的可选档。

### 3.3 4-bit 的精度风险与验证要求（不可跳过）

1. **图像判读任务对量化最敏感**：视觉 token 的细粒度差异（如鼓膜钙化斑片、皮肤镜蓝白幕）
   在 4-bit 下有可观测的灵敏度下降。
2. **验收口径**：合并后的 fp16 模型与 4-bit 模型**在同一留出集上跑一致性对比**，
   图像判读标签一致率 < 95% 时，图像任务保留 fp16/8-bit，仅文本路由走 4-bit。
3. **校准集必须同域且纯文本**：`remote_train.sh --stage quant` 自动从
   `datasets/sft/consult/train.jsonl` 取前 256 条（构造上不含 `<image>`），避免把多模态
   占位符喂给 AWQ 校准。

---

## 4. 落地步骤清单（勾选式）

- [ ] 联网机：`build_sft_dataset.py` 跑完，`data/sft/mix/{train,val,test}.jsonl` 非空
- [ ] 联网机：`pack_offline_bundle.py --all` 产出 `bundle/`，`--verify` 全绿
- [ ] 联网机：确认 `model/Qwen2.5-VL-7B-Instruct/` 含 `config.json` + `preprocessor_config.json`
- [ ] 联网机：（走 GGUF 路径时）`source/llama.cpp` 已随包
- [ ] 传输：`scp -r bundle user@server:/data/finetune/`
- [ ] 远端：`install_offline.sh` 装环境，`python -c "import swift, torch; print(torch.cuda.is_available())"` 为 True
- [ ] 远端：`remote_train.sh --stage train`，观察 loss 与显存峰值（`nvidia-smi dmon`）
- [ ] 远端：`remote_train.sh --stage merge` → `--stage quant`，记录两种模型体积
- [ ] 远端：（可选）`remote_train.sh --stage gguf` → 拷回 `.gguf` + `mmproj` 导入 Ollama
- [ ] 本机：4-bit 与 fp16 留出集一致性对比，决定图像任务是否退化到 8-bit

## 5. 已知风险与回退

| 风险 | 触发条件 | 回退动作 |
|---|---|---|
| wheel 平台不匹配 | 远端是 aarch64 / Python 3.11 | 打包时改 `--platform manylinux2014_aarch64 --python-version 311`；或远端用 conda 预装 torch 后只装纯 Python 依赖 |
| `flash-attn` 缺失 | 未随包（需编译） | 已默认 `ATTN_IMPL=sdpa`；若需速度，远端有 nvcc 时本地 `pip install flash-attn --no-build-isolation` |
| 40GB 卡 OOM | bs>1 或 `max_pixels` 过大 | 降 `BS=1` + `GRAD_CKPT=true`；或 `--quantization_bit 4` 走 QLoRA；再不行 `MAX_PIXELS=200704` |
| AWQ 校准失败（多模态） | 校准集混入 `<image>` | 已自动生成纯文本校准集；仍失败则改 `--quant_method gptq` |
| 离线包被截断 | scp 中断 | `MANIFEST.sha256` 逐文件校验，只重传缺失项 |
