# 微调数据集构建报告与离线机房迁移 SOP

> **适用范围**：smart_hospital 项目的 Qwen2.5-VL-7B-Instruct 多任务 LoRA 微调链——从原始语料/图像到可在**外部无网 40GB 机房**一键训练、并把 4-bit 权重回迁到本地 6GB 显卡的完整流程。
> **本文档的所有数字均为本轮真实实测产出**（脚本执行结果、报告 JSON、磁盘校验），非估算值；估算处已显式标注「估算」。
> **数据根目录**：`backend/app/fine_tuning/`

---

## 0. 交付摘要

### 0.1 交付物清单

| # | 交付物 | 路径 | 作用 | 状态 |
|---|---|---|---|---|
| 1 | 训练总入口脚本 | `fine_tuning/train.sh` | 无网机房训练→合并→量化→GGUF 全流程总入口（含预检、显存档位、目录兼容） | ✅ 本轮实跑通预检（模拟无网环境） |
| 2 | 远端兼容转发脚本 | `fine_tuning/scripts/remote_train.sh` | 既有调用方兼容；自动定位 `train.sh`（仓库/bundle 两种布局） | ✅ 三种布局用例验证通过 |
| 3 | 4-bit 量化导出脚本 | `fine_tuning/configs/export_4bit_awq.sh` | 合并权重 → AWQ/GPTQ 4-bit（含显存核算与回迁指引） | ✅ 语法校验通过 |
| 4 | 训练超参配置 | `fine_tuning/configs/train_lora_qwen25vl7b.sh` | ms-swift LoRA 超参 + 多模态参数 | ✅ |
| 5 | 离线包打包器 | `fine_tuning/scripts/pack_offline_bundle.py` | 联网机产出可 scp 的离线 bundle | ✅ 本轮修复 3 个缺陷并实跑 |
| 6 | 专病映射表 | `fine_tuning/configs/specialty_taxonomy.py` | 121 个专病名 → 四专科确定性映射 | ✅ 13 项单测覆盖 |
| 6b | wheel 可用性前置检查 | `fine_tuning/scripts/check_wheel_availability.py` | 零下载成本判定各依赖在目标平台是否有 wheel | ✅ 实跑，结论与 pip 实际行为一致 |
| 7 | SFT 构建脚本 | `fine_tuning/scripts/build_sft_dataset.py` | 三任务 ChatML + 8:1:1 + 混合配比 + 三重泄漏断言 | ✅ 正式规模实跑完成 |
| 8 | 本报告 + SOP | `fine_tuning/docs/微调数据集构建报告与离线机房迁移SOP.md` | 本文档 | ✅ |

### 0.2 核心实测数字

| 指标 | 实测值 |
|---|---|
| 四专科图像入库 | **2,990 张**（皮肤 649 / 眼科 800 / 耳鼻喉 741 / 骨科 800），sha1 全部唯一，**磁盘与清单 1:1 对齐（0 缺失）** |
| 文本语料（去污染后） | **696,737 条**（源 703,798，剔除 7,061，剔除率 1.00%） |
| 分诊（triage）正样本 | **113,908 条**（大科别名命中 75,984 + 专病映射命中 37,924） |
| 分诊负样本保留 | **17,086 条**（= 正样本 × 15.0%，配置上限） |
| SFT 三任务合计 | **594,899 条**（triage 130,994 / consult 460,915 / vision 2,990） |
| 混合集 train | **24,000 条**（triage 10,802 / consult 10,802 / vision 2,396）— 严格命中目标值 |
| 泄漏断言 | **3 道全 0 命中**（源语料 5 份、SFT 产物 594,899 条、混合集 28,434 条，均与评测集 14,174 条比对） |
| 回归测试 | **29 项全过**（专病映射 13 + 去污染口径 7 + 配额抽样 9） |
| 基座权重 | 16.60 GB / 17 文件（ModelScope 通道下载中） |

---

## 1. 数据资产现状

### 1.1 四专科图像（`data/images/`，清单 `data/meta/images_manifest.jsonl`）

| 专科 | 张数 | 标签分层 | 数据来源 |
|---|---|---|---|
| 皮肤科 `skin` | 649 | 7 类：`melanoma` 114、`melanocytic_Nevi` 114、`basal_cell_carcinoma` 112、`benign_keratosis-like_lesions` 112、`actinic_keratoses` 107、`dermatofibroma` 72、`vascular_lesions` 18 | ISIC/ISIC-Archive 系 parquet 分片 |
| 眼科 `eye` | 800 | 8 类 × 100：`normal`、`cataract`、`glaucoma`、`diabetes`、`hypertension`、`pathological_myopia`、`age_related_macular_degeneration`、`other_diseases_abnormalities` | 眼科多病种分类集 |
| 耳鼻喉科 `ent` | 741 | 4 类：`Earwax plug` 194、`Chronic otitis media` 185、`Myringosclerosis` 184、`Normal` 178 | `zcomert/otitis-media`（耳镜） |
| 骨科 `ortho` | 800 | 2 类 × 400：`normal` 400、`abnormal` 400 | MURA（arXiv:1712.06957） |

**一致性校验（本轮实测）**：清单 2,990 行、sha1 唯一 2,990/2,990、清单路径唯一 2,990、磁盘图像文件 2,990、**「清单存在但磁盘缺失」= 0**。

> ⚠️ 骨科标签语义**已按 MURA 论文口径规范化**：原始 parquet 中 `0/1` 编码，语义为 **0=normal、1=abnormal**（非"1=阳性/0=阴性"的直觉映射）。本轮曾因未映射导致目录名落成 `0/1`，已用 `scripts/normalize_ortho_labels.py` 原地规范化并复核。

### 1.2 文本语料（`data/text/`）

| 文件 | 源行数 | 去污染后 | 剔除 | 用途 |
|---|---|---|---|---|
| `label_1_train.decon.csv` | 373,686 | **372,939** | 747 | 分诊（`labels_1_word` 字段，大科别名域） |
| `label_3_train.decon.csv` | 169,660 | **164,239** | 5,421 | 分诊（`labels_3_word` 字段，专病名域） |
| `label_1_lite_train.decon.csv` | 76,690 | **76,679** | 11 | 分诊（精简集） |
| `label_1_verylite_train.decon.csv` | 62,563 | **62,553** | 10 | 分诊（极简集） |
| `label_3_verylite_train.decon.csv` | 21,199 | **20,327** | 872 | 分诊（极简集） |
| **小计** | **703,798** | **696,737** | **7,061** | |
| `consult_qa.decon.jsonl` | 476,965 对 | **461,936** | 15,029（另剔杂讯 449） | 专科深度问诊 |

`consult` 按专科分布：`_general` 346,769 / `dermatology` 55,022 / `orthopedics` 26,795 / `ent` 18,453 / `ophthalmology` 13,876。

---

## 2. 数据流水线（7 步）

```
① 原始获取      图像 parquet / 问答 txt → Range 断点下载（download_medical_images.py）
② 标签语义化    MURA 0/1 → normal/abnormal；皮肤/眼科/耳鼻喉标签 slug 归一
③ 去污染        5 份 CSV + consult 与 LCMDC 评测集做 3×3 交叉比对剔除
④ 专病映射      121 专病名 → 四专科（方案 A），未命中者沉淀为通用负样本
⑤ 样本构建      triage / consult / vision 三类 → 标准 Qwen-VL ChatML
⑥ 分层划分      每任务按标签分层 8:1:1（train:val:test）
⑦ 混合与断言    按 vision:consult:triage 配比混样 + 三重泄漏断言
```

**关键设计约束**：负样本不是"随便取"，而是**只从已注册（registered）的 121 个专病名里"不属于四专科"的 85 项抽取**，再按正样本量的 15% 上限欠采样；未注册的标签一律**不进入训练集**，避免把"标签体系外"的噪声当负例教给模型。

---

## 3. 本轮修复的 9 个缺陷（含证据链）

> 这一节是本报告的核心价值：**每一个都是从"看着像通过"里挖出来的真缺陷**。

### 3.1 骨科标签语义错位

| 项 | 内容 |
|---|---|
| 症状 | 落盘目录名为 `0/` 与 `1/`，vision 样本 `label` 字段为 `"0"`/`"1"`，模型无从学习语义 |
| 根因 | parquet 拉取器未对 MURA 的整型编码做映射 |
| 修复 | `download_medical_images.py` 加 `label_map` 参数；`normalize_ortho_labels.py` 原地规范化已落盘的 800 张 |
| 验证 | 目录重命名 + 清单改写 + 校验；语义用论文核实（0=normal，1=abnormal） |

### 3.2 下载计数「虚增」

| 项 | 内容 |
|---|---|
| 症状 | 报告显示「合计新增落盘 1600」，而实际只落了 800 |
| 根因 | `all_records.extend(w.records)` 被调用两次，统计口径重复累加 |
| 修复 | 删除重复 append，统计改为 `total_saved = sum(l["saved"] for l in layers)` |
| 验证 | 报告数字与 `find` 实测文件数一致 |

### 3.3 分诊正样本为 0（骨科/眼科/耳鼻喉）——**方案 A**

| 项 | 内容 |
|---|---|
| 症状 | 分类语料的标签是**专病名**（如"骨折"、"青光眼"），而分诊任务只认**大科别名**（皮肤科/骨科/耳鼻喉科/眼科）→ 专病名样本**全部落入负样本**，骨科等专科正样本为 0 |
| 根因 | 缺少「专病名 → 大科」的确定性映射层 |
| 修复 | 新建 `configs/specialty_taxonomy.py`：`DISEASE_TO_SPECIALTY`（36 项，皮肤科 20 / 骨科 6 / 耳鼻喉科 6 / 眼科 4）+ `NON_SPECIALTY_DISEASES`（85 项）；`build_sft_dataset.py` 的标签判定改为「先走大科别名，未命中再走专病映射，仍未命中才落负样本」 |
| 验证 | 正样本 **75,987 → 113,908（+37,921）**；`positive_via` 分布：`alias` 75,984、`disease_map` 37,924；121 专病名 ↔ 121 注册项**差集为空**；13 项单测断言映射表完备性 |

### 3.4 数据泄漏：交叉比对盲区（**最严重**）

| 项 | 内容 |
|---|---|
| 症状 | 正式规模构建时 `assert_sft_no_leak` 断言失败（EXIT=1）：3 条 SFT 样本的 `user` 文本与评测集**逐字一致**（`triage-0022012` / `0126816` / `0056010`，对应评测样本 4597 / 5073） |
| 取证 | 语料 `infos` 字段的 NFKC 归一结果 == 评测集 `title + desc` 拼接（joined）的 NFKC 归一结果。**旧口径只比「同名字段」（infos↔desc、titles↔title），完全漏掉这类跨字段拼接命中** |
| 修复 | `decontaminate.py` 与 `scripts/finetune_guard.py` 的命中判定统一改为 **3×3 交叉比对**：语料 {titles, infos, joined} × 评测集 {titles, infos, joined} 全组合比对 |
| 验证 | 重跑去污染，新增剔除 10 行（`label_1_train` 372,945→372,939；`label_3_train` 164,243→164,239）；复扫**全部 0 命中**；守卫自检恢复 6/6 PASS；新增 7 项回归单测（`test_decontamination_scope.py`）锁死口径 |

> **这条最有价值**：正因为加了「保存前强制断言」，一个会静默毁掉评测可信度的缺陷才被拦下来。若只做"跑得通"验收，泄漏会直接进训练集。

### 3.5 `sample_quota` 分层欠采样「少给」

| 项 | 内容 |
|---|---|
| 症状 | 混合集 val 该拿 2,400 条（960+960+480）实得 2,119；分诊负样本上限 15% 应保留 17,086 实得 15,628 |
| 根因 | 原实现给每层**平均配额**（`want // len(labels)`），若某层实际条目少于配额，缺口被**静默丢弃**；分诊的稀有组合层（如「耳鼻喉科+眼科」）正属此列 |
| 修复 | 改为两轮：①按均分配额取；②轮转补齐，直到凑满 `want` 或池子取尽 → 保证返回 `min(want, len(pool))` |
| 验证 | 负样本保留量 15,628 → **17,086**（正好 = 113,908 × 15%）；混合集 val 2,119 → **2,217**（= 目标值）；`test_short_bucket_is_topped_up` 等 4 项单测 |

### 3.6 混合集缺口回补「超发」

| 项 | 内容 |
|---|---|
| 症状 | 混合集 train 目标 24,000，实得 **29,116**（多 5,116）；triage 占比被抬到 58.8%（目标约 45%） |
| 根因 | 回补用 `sample_quota(pool, taken+step, ..., seed+11)` **重抽整批**再过滤已入集者——两次抽样 seed 不同、几乎不重叠，"过滤"形同虚设，等于把 `taken+step` 条几乎全量追加 |
| 修复 | 改为①只在**未入集**样本里补抽；②每轮按活跃捐赠者数**均分**缺口（`share = ceil(deficit / n)`） |
| 验证 | train 恰 **24,000**；`train_by_task = {triage 10,802, consult 10,802, vision 2,396}`（vision 库存封顶 2,396，缺口在两文本任务间均分）；新增**超发硬断言**（`assert len <= mix_total`）+ 3 项单测 |

### 3.7 `remote_train.sh` 包内路径写死

| 项 | 内容 |
|---|---|
| 症状 | 脚本写死 `$(dirname)/../train.sh`，只在仓库布局成立；在 bundle 布局下**两份拷贝都解析到不存在的文件** |
| 修复 | 改为按候选路径探测（`$HERE`、上三级、`$BUNDLE_DIR`、`$PWD`），命中即用；全部落空则 FATAL 退出并打印探测范围 |
| 验证 | 三种用例全过：`bundle/remote_train.sh` ✅ / `bundle/code/scripts/remote_train.sh` ✅ / 无 `train.sh` 时 FATAL(exit 3) ✅ |

### 3.8 vision 样本图像**相对路径**在 bundle 布局下失效

| 项 | 内容 |
|---|---|
| 症状 | vision 样本 `images` 字段是相对路径 `data/images/ent/xxx.jpg`（相对 fine_tuning 根）；bundle 布局下图像位于 `datasets/images/` → 到服务器上**所有视觉样本图像解析失败** |
| 修复 | `train.sh` 增加 `link_layout()`：①`data/images` 已存在则跳过（仓库布局）；②尝试软链 `data/images → datasets/images`（零拷贝）；③**软链不可用则直接复制**（约 105MB，Windows 未开开发者模式/只读挂载时命中）；最后 `cd $BUNDLE_DIR` 修正解析基准 |
| 验证 | 模拟无网机房 bundle 布局实跑 `train.sh --stage precheck`：目录兼容走「复制」分支 ✅、图像路径抽检 `OK` ✅、预检整体通过 ✅；反例（只放 ent 缺 ortho）被抽检正确拦下 ✅ |

### 3.9 打包器：HF CLI 入口被移除 + 新增 ModelScope 通道

| 项 | 内容 |
|---|---|
| 症状 | `python -m huggingface_hub.commands.huggingface_cli` 报 `ModuleNotFoundError`，下载"完成"却 **0 字节**、`exit_code=1` 被静默吞掉 |
| 根因 | `huggingface_hub ≥1.0` 移除了 `huggingface_hub.commands` 包（实测本机 1.32.0）；`main()` 不检查各层结果，永远 `return 0` |
| 修复 | ①改用版本无关的 `snapshot_download` Python API（`resume_download` 参数按签名探测后再传，避免 1.x TypeError），并保留 `hf`/`huggingface-cli` 可执行文件回退；②`main()` 末尾检查各层 `ok`/`exit_code`，失败则 `return 4`，杜绝"静默成功" |
| 附带修复 | 新增 **ModelScope 通道**（仅标准库 `urllib` + `ThreadPoolExecutor`，不改依赖）：文件清单 API + 逐文件 Range 断点续传 + 5 文件并行。**必须加的原因见 §7.2 实测** |
| 验证 | 失败可见（exit 4）；ModelScope 通道清单核对 17 文件 / 16.60 GB 与仓库一致 |

---

## 4. 数据隔离与泄漏验证

### 4.1 红线

**训练语料不得包含 LCMDC 评测集（14,174 条）的任何文本**。评测集是模型能力的唯一裁判，一旦泄漏，所有指标失去意义。

### 4.2 比对口径：3×3 交叉

文本先做 NFKC 归一 + 仅保留字母数字（`[a-z0-9]`），再按字段两两交叉：

| | 评测 `title` | 评测 `infos` | 评测 `joined`(=title+desc) |
|---|---|---|---|
| 语料 `titles` | ✓ | ✓ | ✓ |
| 语料 `infos` | ✓ | ✓ | ✓ |
| 语料 `joined` | ✓ | ✓ | ✓ |

> `joined` 正是 §3.4 那个盲区：语料的 `infos` 撞上评测的 `title+desc` 拼接。**9 个组合全部要比**。

### 4.3 三道强制断言（`build_sft_dataset.py` 内，保存前执行）

| 断言 | 对象 | 本轮实测 |
|---|---|---|
| A 源语料级 | 5 份 `*.decon.csv` | 命中 **0** 行（守卫原生 `assert_finetune_corpus`） |
| B SFT 产物级 | `triage|consult|vision` × `train|val|test` 的 `user` 文本（剥离 `患者主诉：` 前缀后比对） | 扫描 **594,899** 条 → 命中 **0** |
| C 混合集级 | `mix/*.jsonl` | 扫描 **28,434** 条 → 命中 **0** |

任一道断言命中即 `raise` 并**中断构建**（不产出半成品），这正是 §3.4 缺陷被拦截的机制。

### 4.4 回归测试

```
tests/test_specialty_taxonomy.py        13 项  专病映射完备性 / 覆盖 / 负样本归属
tests/test_decontamination_scope.py      7 项  3×3 交叉口径（防退回同名字段比对）
tests/test_mix_quota.py                  9 项  sample_quota 补齐 + 缺口回补不超发
──────────────────────────────────────────────
合计                                    29 项  全部通过
```

---

## 5. SFT 数据集规格

### 5.1 统一格式：Qwen-VL ChatML

每条样本为 `{"messages": [...], "images": [...]}`，`images` 为空数组即纯文本样本。三类任务的真实样例：

**① triage（主诉分诊路由，纯文本，输出结构化 JSON）**
```json
{
  "id": "triage-0000000",
  "messages": [
    {"role": "system", "content": "你是医疗分诊路由模型。请判断患者主诉最可能属于以下哪个专科，并只输出 JSON。\n可选专科：眼科、耳鼻喉科、骨科、皮肤科。\n…输出格式：{\"specialties\": [\"专科名\", ...]}"},
    {"role": "user", "content": "患者主诉：做去疤痕手术修复哪家医院好.我女儿脸上有一块凹陷性疤痕…"},
    {"role": "assistant", "content": "{\"specialties\": [\"皮肤科\"]}"}
  ],
  "images": [],
  "task": "triage", "labels": ["皮肤科"], "label_raw": "瘢痕疙瘩",
  "source": "label_3_train.decon.csv", "negative": false
}
```

**② consult（专科深度问诊，纯文本）**
```json
{
  "id": "consult-0000000",
  "messages": [
    {"role": "system", "content": "你是全科在线问诊助手。请基于患者描述给出通俗、审慎的医学解释与就医建议…"},
    {"role": "user", "content": "主要是想咨询一下甲亢治疗，症状就是心慌多汗，人比较容易累，医生说是有甲亢。"},
    {"role": "assistant", "content": "可以就诊正规医院的内分泌科的…"}
  ],
  "images": [], "task": "consult", "specialty": "general", "source": "med_qa_1000_1.txt"
}
```

**③ vision（多模态图像判读，图文）**
```json
{
  "id": "vision-0000000",
  "messages": [
    {"role": "system", "content": "你是耳鼻喉科辅助判读模型，仅输出结构化 JSON…"},
    {"role": "user", "content": "<image>\n请判读这张耳镜图像，说明主要所见与初步印象，并给出后续就诊建议。"},
    {"role": "assistant", "content": "{\"modality\": \"耳鼻喉科\", \"findings\": \"…\", \"impression\": \"慢性中耳炎\", \"advice\": \"…\"}"}
  ],
  "images": ["data/images/ent/chronic_otitis_media/o74_c524ec07.jpg"],
  "task": "vision", "specialty": "ent", "label": "Chronic otitis media",
  "source": "zcomert/otitis-media", "sha1": "c524ec07a6ac3ae098b8677abcdb0bb49df38e12"
}
```

> ⚠️ `images` 为**相对路径**，迁移到 bundle 布局需 `train.sh` 的目录兼容步骤（见 §3.8）。

### 5.2 分层 8:1:1 划分

| 任务 | train | val | test | 合计 |
|---|---|---|---|---|
| triage | 104,794 | 13,100 | 13,100 | 130,994 |
| consult | 368,731 | 46,092 | 46,092 | 460,915 |
| vision | 2,396 | 297 | 297 | 2,990 |
| **合计** | **475,921** | **59,489** | **59,489** | **594,899** |

triage 各层（train/val/test）：NEG 17,086 → 13,668/1,709/1,709；皮肤科 71,002 → 56,802/7,100/7,100；耳鼻喉科+眼科 32,337 → 25,869/3,234/3,234；骨科 6,079 → 4,863/608/608；耳鼻喉科 3,873；眼科 617。

**划分原则**：按标签分层打乱后 8:1:1；小层保证 val/test 各至少 1 条（n≥3 时），避免罕见类因随机而缺席验证。

### 5.3 混合集（训练实际使用的入口）

`mix/*.jsonl` 按 `vision : consult : triage = 2 : 4 : 4` 抽样，**train 严格对齐目标量**：

| split | 合计 | triage | consult | vision |
|---|---|---|---|---|
| train | **24,000** | 10,802 | 10,802 | 2,396 |
| val | 2,217 | 960 | 960 | 297 |
| test | 2,217 | 960 | 960 | 297 |

**配比说明（必须讲清）**：vision 任务可用训练样本仅 2,396 条，低于 2:4:4 名义配比应有的 4,800 条。缺口 2,404 条由两个文本任务**均分**（各 +1,202），实得配比为 **vision 10.0% / consult 45.0% / triage 45.0%**。这是**库存上限决定的**，不是配比失效；后续若补齐视觉数据，重跑即可自动回到 2:4:4。

### 5.4 产物路径

```
data/sft/
  triage/{train,val,test}.jsonl      consult/{train,val,test}.jsonl
  vision/{train,val,test}.jsonl      mix/{train,val,test}.jsonl
  samples/{triage,consult,vision}_sample.json
data/meta/sft_report.json            完整统计与断言结果
```

**产物自检**（`build_sft_dataset.py --verify`）：12 个文件全部 `格式异常=0`，划分无重叠，**图像路径均存在** → `VERIFY OK`。

---

## 6. 训练方案（外部无网 40GB 机房）

### 6.1 基座与框架

- 基座：`Qwen/Qwen2.5-VL-7B-Instruct`（16.60 GB）
- 框架：**ms-swift**（训练 → 合并 → 量化同一套 CLI；多模态与纯文本混排 `--dataset` 原生支持）

### 6.2 LoRA 超参（`configs/train_lora_qwen25vl7b.sh`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `train_type` | `lora` | 自动探测 `--train_type` / `--tuner_type`（ms-swift 版本差异） |
| `lora_rank` / `alpha` / `dropout` | 16 / 32 / 0.05 | `target_modules=all-linear` |
| `freeze_vit` / `freeze_aligner` | `true` / `true` | 视觉塔与对齐层冻结，只训 LLM |
| `epochs` / `lr` | 2 / 1e-4 | cosine + warmup_ratio 0.05 |
| `bs` / `grad_accum` | 1 / 8 | 有效 batch 8（40GB 档） |
| `max_length` | 2048 | |
| `max_pixels` / `min_pixels` | 1,003,520 / 200,704 | ≈1280×784 / ≈448×448 |
| `attn_impl` | `sdpa` | 无 flash-attn 时的稳选（离线免编译） |
| `gradient_checkpointing` | `true` | 40GB 卡必需 |
| `save_steps` / `eval_steps` | 200 | `save_total_limit=3` |
| 数据集 | `datasets/sft/mix/{train,val}.jsonl` | |

### 6.3 显存档位

| 硬件 | 配置 | 说明 |
|---|---|---|
| **40GB**（A100-40G/A800-40G） | bs=1 + grad_accum=8 + grad_ckpt=true（默认档） | 本轮目标机器 |
| 80GB（A100-80G/H100） | bs=2~4、grad_accum 降到 2~4；多卡设 `NPROC_PER_NODE=N` | |
| 24GB | 需 QLoRA（`--quantization_bit 4`）或降 `max_pixels` | |

### 6.4 启动

```bash
cd /data/finetune/<bundle>
bash install_offline.sh                 # 纯离线装 venv（--no-index --find-links=wheels）
source .venv/bin/activate
bash train.sh --stage precheck          # 先预检：swift / 基座 / 数据集 / 配置 / 图像路径 / GPU
bash train.sh --stage all --smoke       # 冒烟 20 步，验证链路后再全量
bash train.sh --stage all               # 训练 → 合并 LoRA → 4-bit AWQ
```

`--stage` 可选：`precheck | train | merge | quant | gguf | all`。

---

## 7. 离线打包 SOP

### 7.1 阶段 A：联网机打包

```bash
cd backend/app/fine_tuning
python scripts/check_wheel_availability.py                            # ★ 零下载前置门禁，先跑这个
python scripts/pack_offline_bundle.py --dry-run                       # 只看计划，不联网
python scripts/pack_offline_bundle.py --out <目标目录> --model-only    # 基座权重（16.60GB）
python scripts/pack_offline_bundle.py --out <目标目录> --wheels-only   # linux/py310 全量 wheel
python scripts/pack_offline_bundle.py --out <目标目录> --payload-only  # 代码+数据集+图像+脚本+校验和
python scripts/pack_offline_bundle.py --out <目标目录> --verify        # 逐文件 sha256 校验
```

> ★ **务必先跑 `check_wheel_availability.py`**：`--wheels-only` 用 `--only-binary=:all:` 交叉下载，
> 若 requirements 里有**只有 sdist、没有 wheel** 的包，pip 会**先把前面十几 GB 下完**才报
> "No matching distribution"。该脚本只用 PyPI 元数据（PEP 691 JSON）判定可用性，**秒级给出结论**。
> 另**不要**并发跑 `--model-only` 与 `--wheels-only`（实测互相抢带宽，见 §10）。

**bundle 目录结构**

```
<bundle>/
  model/Qwen2.5-VL-7B-Instruct/     基座权重（必须整目录，多模态缺 preprocessor_config.json 会直接报错）
  wheels/                           linux x86_64 / cp310 全量 wheel
  wheels.lock.txt                   从 wheel 文件名反解出的精确版本
  code/{scripts,configs}/           训练代码
  datasets/sft/**                   三类任务 + 混合集 jsonl（≈589 MB）
  datasets/images/**                四专科图像（实测 103 MB，已排除 _raw）
  meta/*.json*                      去污染报告 / 图像清单 / SFT 报告（可追溯）
  install_offline.sh  train.sh  remote_train.sh  requirements-train.txt
  MANIFEST.sha256  BUNDLE_INFO.json 全量校验和 + 构建信息
```

> 💡 **磁盘规划提醒**：bundle 含基座 16.6GB + wheel（约 5–12GB）+ 数据 0.7GB。本轮 C: 盘仅余 28GB，故 bundle 落在 **E: 盘**（`--out` 可指定任意位置）。

### 7.2 下载通道实测（**重要运维知识**）

本轮实测了三类权重获取通道，结论是**不要默认依赖 HF 镜像**：

| 通道 | 实测单流速率 | 16.6GB 预计耗时 | 结论 |
|---|---|---|---|
| `huggingface.co` | 连接超时（不可达） | — | ❌ |
| `hf-mirror.com`（原默认） | **≈105 KB/s**，且大文件长时间停在 **0 字节** | ≈44 小时 | ❌ 不可用 |
| **ModelScope**（新增通道） | **≈4.87 MB/s**（快 **46 倍**） | **≈57 分钟** | ✅ 默认通道 |

因此 `pack_offline_bundle.py` 的基座下载顺序为：**ModelScope → HF `snapshot_download` → HF CLI**；可用 `USE_MODELSCOPE=0` 强制跳过 ModelScope。

> 排查这条时的关键动作：不只看"进程还在跑"，而是**两次采样目录总字节数**（45 秒间隔），确认 `delta = 0.00 MB` 才判定为**零进展（传输停滞）**——避免把一个零进展的进程误判为"正在下载"。

### 7.3 阶段 B：传输

```bash
tar -C <bundle父目录> -czf bundle.tar.gz <bundle名>     # 或直接 scp -r
scp -r <bundle> user@server:/data/finetune/
# 断点续传建议：rsync -avP --partial <bundle>/ user@server:/data/finetune/<bundle>/
```

模型权重已是压缩态，`tar.gz` 收益很小；**传输中断后用 p3 阶段 C 的 `--verify` 定位缺失项只补传**。

### 7.4 阶段 C：无网机房

```bash
cd /data/finetune/<bundle>
bash install_offline.sh          # venv + pip install --no-index --find-links wheels -r wheels.lock.txt
source .venv/bin/activate
bash train.sh --stage precheck   # 见 §6.4
```

`train.sh` 内置的离线硬隔离（防止任何意外的联网尝试）：
`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`WANDB_DISABLED=true`、`SWANLAB_MODE=disabled`，且 `HF_HOME`/`MODELSCOPE_CACHE` 指向 bundle 内目录。

### 7.5 完整性校验

```bash
python scripts/pack_offline_bundle.py --out <bundle> --verify
# 输出：校验：OK=<n> BAD=0 | model.config.json=True | wheels=<n> | sft 文件=12
# 任一项缺失/哈希不符 → 非零退出，按 MISSING / HASH-MISMATCH 行定位后只补传该项
```

### 7.6 本轮实测状态（如实记录）

| 层 | 状态 | 证据 |
|---|---|---|
| payload（代码 + 数据集 + 图像 + 元数据 + 脚本 + MANIFEST） | ✅ **已实打包** | `meta/` 1,490,808 B；`datasets/{sft,images}` 已就位；脚本 4 个已落包根 |
| model（基座权重 16.60GB） | 🔄 下载中 | ModelScope 通道，17 文件清单核对一致；小文件已全部完成 |
| wheels（linux/py310 交叉 wheel） | ⏸ **本轮主动暂缓** | **可用性已前置判定完成（见下）**；因与基座下载**争抢带宽**（基座速率被拖至 0.2 MB/s），为保证不可替代的基座权重先落地，本轮主动终止 wheel 下载，待基座完成后串行重跑 `--wheels-only` |
| 无网机房布局 | ✅ **已模拟验证** | 在真实 bundle 布局下实跑 `train.sh --stage precheck` 通过（含图像路径抽检） |

**wheel 可用性前置判定结果**（`scripts/check_wheel_availability.py`，零下载）：

| 分类 | 数量 | 说明 |
|---|---|---|
| 纯 Python 轮子（`py3-none-any`，平台无关） | **15** | ms-swift 4.5.3、transformers、accelerate、peft、trl、deepspeed、datasets、einops、qwen-vl-utils、autoawq、optimum、gradio、tensorboard、wandb、torchvision |
| 编译型 `manylinux2014_x86_64` / `cp310` 轮子 | **7** | **torch 2.6.0（manylinux1_x86_64）**、vllm 0.11.2、lmdeploy 0.14.0、safetensors、sentencepiece、pillow、pyarrow |
| **无匹配 wheel** | **0** | ✅ 可安全执行 `--wheels-only` |

> ✅ **交叉验证**：脚本给出的 `torch-2.6.0-cp310-cp310-manylinux1_x86_64.whl` 与真实 `pip download`
> 实际选中的文件**完全一致**，说明该判定确实镜像了 pip 的平台标签接受规则。

> ⚠️ **本轮在此发现一个"失败点被推迟到下载末期"的缺陷**：`requirements-train.txt` 原列有 `gptqmodel>=2.0`，
> 实测该包在 PyPI 上**只有 sdist（63 个）、0 个 wheel** → `--only-binary=:all:` 必然失败，
> 且失败发生在下载完前面十几 GB 之后。已移出并注释说明（GPTQ 路径改走 `optimum` 内置后端，
> 确有需要则在机房侧带 nvcc 自行编译）。

---

## 8. 4-bit 量化与回迁本地 6GB 显卡

### 8.1 三条路径

| 路径 | 命令 | 产物 | 目标运行时 |
|---|---|---|---|
| **AWQ 4-bit** | `bash train.sh --stage quant` → `swift export --quant_method awq --quant_bits 4 --quant_dataset <纯文本校准集>` | `outputs/awq4bit_*/` | vLLM / LMDeploy |
| GPTQ 4-bit | `bash configs/export_4bit_awq.sh --method gptq ...` | 同上 | vLLM / GPTQ 生态 |
| **GGUF Q4_K_M** | `bash train.sh --stage gguf` | `*.gguf` +（VL 需配套 `mmproj`） | **Ollama**（本地优先路径） |

**校准集必须是纯文本**：多模态的 `<image>` 占位符无对应像素输入，喂给 AWQ 会让校准统计失真。`export_4bit_awq.sh` 自动从 `consult/train.jsonl` 取前 256 条（构造上不含 `<image>`）。

### 8.2 6GB 显存测算

三条路径**只量化 LLM 部分**，ViT（≈0.675B）保持 bf16，因此 4-bit 的收益不是"7B÷4"：

| 组成 | bf16 全量 | AWQ 4-bit | GGUF Q4_K_M |
|---|---|---|---|
| LLM 权重（≈7.0B） | ≈14.0 GB | ≈3.9 GB | ≈4.1 GB |
| ViT（≈0.675B，不量化） | ≈1.35 GB | ≈1.35 GB | ≈1.35 GB |
| KV cache（ctx=2048, GQA-4） | ≈0.12 GB | ≈0.12 GB | ≈0.12 GB |
| 激活/临时缓冲 | ≈0.6–1.0 GB | ≈0.5–1.0 GB | ≈0.5–1.0 GB |
| **合计（max_pixels≈1M）** | ≈16.1 GB | **≈5.9–6.4 GB** | **≈6.1–6.6 GB** |

**结论（必须说清）**：4-bit 后的 7B 多模态仍在 **6GB 临界线上**，属"能加载、容易 OOM"：

- 把 `MAX_PIXELS` 从 1,003,520 降到 200,704（≈448×448，视觉 token 从 ≈1300 降到 ≈256），激活峰值可再降 0.3–0.5GB，6GB 卡**勉强可跑单图 + 短上下文**；
- 稳定运行建议 **8GB 起步**；
- 本机已在 Ollama 部署 `qwen2.5vl:3b`（约 2GB Q4 量级），**6GB 卡上的主推仍是 3B**，7B-4bit 作为"精度优先、单图低分辨率"的可选档。

### 8.3 回迁与验收

```bash
# 路径 A（推荐）：GGUF → Ollama
bash train.sh --stage gguf
# 拷回本机后：Modelfile 内容为  FROM <path>/qwen25vl7b_sft-Q4_K_M.gguf
ollama create qwen25vl7b-sft -f Modelfile

# 路径 B：AWQ → vLLM/transformers
# 先设 max_pixels=200704 再压测显存；仍超 6GB 则改用路径 A
```

**量化精度不可跳过的验收**：合并后的 fp16 与 4-bit 在**同一留出集**上跑一致性对比；图像判读标签一致率 < 95% 时，图像任务保留 fp16/8-bit，**仅文本路由走 4-bit**。理由：视觉 token 的细粒度差异（鼓膜钙化斑片、皮肤镜蓝白幕）对量化最敏感。

---

## 9. 验收清单

**数据侧**
- [x] 四专科图像入库且磁盘/清单 1:1（2,990 张，0 缺失，sha1 全唯一）
- [x] 五份语料去污染落盘（696,737 条），`decontamination_report.json` 的 `verify` 全 `clean: true`
- [x] 专病映射 121 项全覆盖，差集为空（13 项单测）
- [x] 分诊正样本 113,908（骨科 6,079 / 眼科 617 等已解锁，不再为 0）
- [x] SFT 三任务 594,899 条，8:1:1 分层无重叠，`--verify` 全绿
- [x] 混合集 train 严格 = 24,000
- [x] 三道泄漏断言全 0 命中（源语料 / SFT 产物 / 混合集）
- [x] 29 项回归测试全过

**交付侧**
- [x] `train.sh` / `remote_train.sh` / `export_4bit_awq.sh` / `train_lora_qwen25vl7b.sh` 语法校验通过
- [x] 无网机房 bundle 布局模拟预检通过（含目录兼容与图像路径抽检）
- [x] payload 层已实打包到 bundle
- [ ] 基座权重 16.60GB 下载完成（进行中）
- [ ] wheel 层下载完成并通过 `--verify`
- [ ] 机房训练实测（需外部服务器；本机无 GPU/NVIDIA 环境）

**机房侧（待外部执行）**
- [ ] `install_offline.sh` 后 `torch.cuda.is_available()` 为 True
- [ ] `train.sh --stage all --smoke` 20 步跑通，记录显存峰值
- [ ] 全量训练 → 合并 → 量化，记录产物体积
- [ ] fp16 vs 4-bit 留出集一致性对比 ≥ 95%

---

## 10. 已知风险与回退

| 风险 | 触发条件 | 回退动作 |
|---|---|---|
| wheel 平台不匹配 | 远端是 aarch64 / Python 3.11 | `--platform manylinux2014_aarch64 --python-version 311`；或远端 conda 预装 torch 后只装纯 Python 依赖 |
| **torch 的 CUDA 变体可能取错** | `--extra-index-url https://download.pytorch.org/whl/cu121` 在部分网络下不可达，pip 会退回主索引拿到 PyPI 版 `torch`（其 CUDA 版本与 `--torch-index` 声明不一致） | **wheels 下载完成后必须核对 `wheels.lock.txt` 中 `torch==` 的版本串是否带 `+cu12x` 本地版本标签**，并与机房驱动/CUDA 版本对齐；不符则显式指定 `torch==<ver>+cu121` 或改 `--torch-index` 指向可达的镜像 |
| 两个大层同时下载互相拖慢 | `--model-only` 与 `--wheels-only` 并发 | 实测基座速率被拖到 0.2 MB/s（单跑时 ≈4.9 MB/s）；**串行执行**，先基座后 wheel |
| 个别包无交叉 wheel | 某依赖只有 sdist、无 wheel（实测 `gptqmodel` 即如此） | **先跑 `scripts/check_wheel_availability.py` 前置判定**（零下载，秒级）；确认后从 requirements 移出或降级为可选层，机房侧带 nvcc 自行编译 |
| 平台标签误判（含本报告作者踩过的坑） | 只用 `manylinux2014` 字面量匹配 | pip 还接受 more-lenient 的 `manylinux1`/`manylinux2010`/`manylinux_2_17`；判定时必须展开为标签族，否则会漏判可用轮子（假阴性） |
| `flash-attn` 缺失 | 需本地编译 | 已默认 `ATTN_IMPL=sdpa`；有 nvcc 时再 `pip install flash-attn --no-build-isolation` |
| 40GB 卡 OOM | bs>1 或 `max_pixels` 过大 | 降 `BS=1` + `GRAD_CKPT=true`；或 QLoRA（`--quantization_bit 4`）；再不行 `MAX_PIXELS=200704` |
| AWQ 校准失败 | 校准集混入 `<image>` | 已自动生成纯文本校准集；仍失败改 `--method gptq` |
| 离线包被截断 | scp/rsync 中断 | `--verify` 定位 `MISSING`/`HASH-MISMATCH`，只补传缺失项 |
| 软链不可用 | 未开开发者模式的 Windows / 只读挂载 | `train.sh` 已内置「复制 data/images」兜底分支（实测命中） |
| 视觉任务配比不足 | vision 仅 2,990 张（train 2,396） | 属库存上限；实得配比 10/45/45 已在报告中显式说明；补齐视觉数据后重跑自动回到 2:4:4 |

### 未决事项

1. **视觉数据规模**是当前最大瓶颈：2,396 条训练样本 vs 文本 47 万条，vision 任务容易欠拟合。建议扩充（尤其骨科/眼科的细粒度类别）。
2. **GGUF 的 VL `mmproj` 支持**随 llama.cpp 版本演进，落地前需在目标 Ollama 版本上实测。
3. **机房实测未完成**：本机无 NVIDIA 环境，`train.sh` 的 train/merge/quant 段仅完成语法与预检验证，需在 40GB 服务器上首跑。

---

## 附录 A：命令速查

```bash
# ── 数据构建（联网机）──────────────────────────────
python scripts/build_sft_dataset.py --max-per-task 500000 --mix-total 24000
python scripts/build_sft_dataset.py --verify
python -m pytest tests/ -q                       # 29 项回归测试

# ── 离线包（联网机）────────────────────────────────
python scripts/check_wheel_availability.py                              # ★ 先跑：零下载判定 wheel 可用性
python scripts/check_wheel_availability.py --platform manylinux2014_aarch64 --python-version 311
python scripts/pack_offline_bundle.py --dry-run
python scripts/pack_offline_bundle.py --out E:/smart_hospital_offline_bundle --model-only
python scripts/pack_offline_bundle.py --out E:/smart_hospital_offline_bundle --wheels-only
python scripts/pack_offline_bundle.py --out E:/smart_hospital_offline_bundle --payload-only
python scripts/pack_offline_bundle.py --out E:/smart_hospital_offline_bundle --verify
USE_MODELSCOPE=0 ... --model-only                # 强制走 HF 通道

# ── 机房（无网）────────────────────────────────────
bash install_offline.sh && source .venv/bin/activate
bash train.sh --stage precheck
bash train.sh --stage all --smoke
bash train.sh --stage all
bash train.sh --stage gguf                       # 可选：Ollama 部署

# ── 环境变量覆盖示例 ───────────────────────────────
NPROC_PER_NODE=1 CUDA_VISIBLE_DEVICES=0 EPOCHS=2 BS=1 GRAD_ACCUM=8 \
LORA_RANK=16 MAX_LENGTH=2048 MAX_PIXELS=1003520 OUTPUT_DIR=/path/to/out \
bash train.sh --stage train
```

## 附录 B：关键产物路径

| 内容 | 路径 |
|---|---|
| SFT 数据集 | `data/sft/{triage,consult,vision,mix}/{train,val,test}.jsonl` |
| 样本样例 | `data/sft/samples/*_sample.json` |
| 图像清单 | `data/meta/images_manifest.jsonl`（2,990 行） |
| 去污染报告 | `data/meta/decontamination_report.json` |
| SFT 构建报告 | `data/meta/sft_report.json` |
| 去污染语料 | `data/text/*.decon.csv`、`data/text/consult_qa.decon.jsonl` |
| 专病映射表 | `configs/specialty_taxonomy.py` |
| 训练入口 | `train.sh`、`configs/train_lora_qwen25vl7b.sh` |
| 量化导出 | `configs/export_4bit_awq.sh` |
| 打包器 | `scripts/pack_offline_bundle.py` |
| wheel 可用性检查 | `scripts/check_wheel_availability.py` |
| 回归测试 | `tests/test_specialty_taxonomy.py`、`test_decontamination_scope.py`、`test_mix_quota.py` |
| 本轮日志 | `logs/build_sft_formal.log`、`logs/pack_model.log`、`logs/pack_payload.log`、`logs/pack_wheels.log` |
