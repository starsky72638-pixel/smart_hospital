# E 盘资产布局与空间释放报告

**项目**：smart_hospital（Qwen2.5-VL 多模态医疗多专科分诊系统）  
**报告生成**：2026-09-25 11:28:13  
**执行方式**：Windows 目录联接（junction）零改动接管，原程序路径不变

---

## 一、执行摘要

| 关键结论 | 数值 |
|---|---|
| 资产标准化根目录 | `E:\smart_hospital\`（`models\` / `data\` / `releases\` 三级布局已建成）|
| **本次 C 盘释放** | **4.57 GiB**（4,908,220,416 B）|
| 释放构成 | 永久移除回收站中**本次迁移改名备份 4 项**（37,569 文件 / 4,802,670,365 B）|
| 目录联接接管 | **7/7 条全部生效**，原路径零改动 |
| E 盘资产总量 | 37,588 文件 / 19.93 GiB |
| 迁移完整性 | 逐文件 sha256 双向比对 **全部一致 ✅**（37,570 文件 / 4.47 GiB）|
| C 盘现状 | 总 300.00 GiB，剩余 **31.49 GiB**（10.5%）|
| E 盘现状 | 总 476.94 GiB，剩余 **95.00 GiB**（19.9%）|

**一句话**：模型 / 数据集 / RAG 语料已全部落到 E 盘并逐文件校验，C 盘原位置改为 7 条目录联接，程序、微调环境、scp 传输链路**均无需改一行代码**；C 盘实收 **4.57 GiB**。

## 二、安全红线遵守声明（逐条对照）

| # | 红线要求 | 实际动作 | 状态 |
|---|---|---|:--:|
| 1 | 严禁触碰 Windows 系统文件与目录（`C:\Windows`、`Program Files`、注册表等）| 全程零访问；仅读写项目目录与 `$Recycle.Bin` 中**标注为本次迁移**的条目 | ✅ |
| 2 | 严禁触碰 `AppData\Local\Docker`（24 GB Docker/Milvus 依赖卷）| 零访问，仅扫描统计体积，未做任何修改/移动/删除 | ✅ |
| 3 | 严禁触碰非本项目软件配置与个人目录 | 零访问（`Desktop` / `Downloads` / `CloudMusic` / `Documents` 等均未动）| ✅ |
| 4 | **绝对禁止全局清空回收站** | 未调用任何「清空回收站」接口；按 `$I` 元数据精确匹配路径含 `migratebak_20260925_` **且前缀为项目目录**的条目 | ✅ |
| 5 | 仅移除本次迁移备份，其余个人文件完整保留 | 移除 **4 项**（本次备份）；**保留 14 项**（你的历史文件，1.20 GiB）| ✅ |

**回收站清理的前后对照（同一账号 SID 实测）：**

| 时点 | 条目数 | 合计体积 |
|---|---:|---:|
| 清理前 | 18 项 | 6,091,052,294 B = 5.673 GiB |
| 清理后 | 14 项 | 1,288,381,929 B = 1.200 GiB |
| **差异** | **−4 项** | **−4,802,670,365 B = 4.47 GiB** |

被移除的 4 项（全部为本任务改名保护产生的备份）：

| 备份路径（原始位置）| 文件数 | 体积 |
|---|---:|---:|
| `...\smart_hospital\data.migratebak_20260925_111203` | 70 | 1,024,192,655 B |
| `...\smart_hospital\backend\app\fine_tuning\data.migratebak_20260925_111203` | 5,623 | 3,311,353,617 B |
| `...\smart_hospital\rag-raw.migratebak_20260925_111203` | 31,876 | 467,124,093 B |
| `...\smart_hospital\backend\app\fine_tuning\outputs.migratebak_20260925_111203` | 0（空目录）| 0 B |
| **合计** | **37,569** | **4,802,670,365 B** |

> 保留的 14 项为 `Downloads\BEH (Bangladesh Eye Hospital) Dataset.zip`（627 MB）、`Desktop\GomokuAI (2) (1)`（395 MB）、`Desktop\新的世界 (1)`（229 MB）、`C:\CloudMusic` 等**你的个人文件**，已逐条确认非本次任务产物，原样保留在回收站内。

## 三、E 盘标准资产布局

```
E:\
├── smart_hospital\                    ← 标准资产根（本次新建）
│   ├── models\
│   │   ├── base\                       ← 基座模型目录
│   │   │   └── Qwen2.5-VL-7B-Instruct  ← junction → 离线 bundle 内实体（零拷贝）
│   │   └── fine_tuned\                 ← 微调 LoRA/合并/AWQ 4bit 产物回流点
│   ├── data\
│   │   ├── rag\                        ← RAG 评测集 + 签名 + 上传
│   │   │   └── rag-raw\                ← ICD-11 / DiseaseKG 原始语料（31,876 文件）
│   │   └── fine_tuning\                ← SFT 训练集 + 四专科医学图像库
│   └── releases\                       ← scp 归档压缩包投放位
├── smart_hospital_offline_bundle\     ← 机房离线包（17.35 GB，含 wheels 217 个）
└── smart_hospital_offline_bundle.tar.gz ← scp 用归档（15.86 GiB）
```

**实测体积（穿透 junction 后的真实内容）：**

| 目录 | 文件数 | 体积 |
|---|---:|---:|
| `models/base` | 17 | 15.46 GiB |
| `models/fine_tuned` | 1 | 22 B |
| `data/rag（不含 rag-raw 子树）` | 71 | 976.75 MiB |
| `data/rag/rag-raw` | 31,876 | 445.48 MiB |
| `data/fine_tuning` | 5,623 | 3.08 GiB |
| `releases` | 0 | 0 B |
| **`E:\smart_hospital\` 合计** | **37,588** | **19.93 GiB** |

其中 7B 基座 `models\base\Qwen2.5-VL-7B-Instruct` 为 **17 文件 / 16,595,981,359 B = 15.46 GiB**，经 junction 指向 `smart_hospital_offline_bundle\model\` 内实体 —— **不重复占盘**（物理只存一份）。

## 四、资产迁移与完整性校验

**校验方式**：逐文件 **sha256 双向比对**（C 盘源 ↔ E 盘目标），强于「文件大小 + 条目数」核对。总用时 12.21 分钟。

| 迁移映射 | 文件数 | 体积 | 结果 |
|---|---:|---:|:--:|
| `data -> data\rag` | 71 | 976.75 MiB | ✅ 全部一致 |
| `fine_tuning\data -> fine_tuning` | 5,623 | 3.08 GiB | ✅ 全部一致 |
| `rag-raw -> data\rag\rag-raw` | 31,876 | 445.48 MiB | ✅ 全部一致 |
| **合计** | **37,570** | **4.47 GiB** | **✅ 全绿（EXIT=0）** |

额外的**解放前收口差分**（`_prepurge_diff.py`）：在删除 C 盘备份之前，再次比对「改名备份内容 vs E 盘实体」，确认备份中**没有任何 E 盘缺失的内容**，差异 **0**，方放行删除。

## 五、C 盘空间释放核算

| 时点 | C 盘剩余 | 说明 |
|---|---:|---|
| 释放前 | 28,905,148,416 B = 26.92 GiB | 4 项备份已移入回收站（尚未真正释放）|
| 释放后 | 33,813,368,832 B = 31.49 GiB | 回收站中本次 4 项已永久移除 |
| **实测净增** | **+4,908,220,416 B = 4.57 GiB** | 其中 4,802,670,365 B 为本次移除量，余 +105,550,051 B 为同期系统自身读写波动 |

> **关于「删除后空间没立刻回来」的说明**：宿主机的安全删除机制会把删除操作转为**移入回收站**，此时文件仍占盘（所以你看到「删了 4.47 GiB 但空间没涨」）。只有把回收站中这 4 项**永久移除**后，空间才真正归还 —— 本节数字即为永久移除后的实测值。

C 盘已用 **268.51 GiB / 300.00 GiB**，剩余 10.5%。

## 六、Windows 目录联接（junction）接管明细

共建立 **7** 条联接，逐条复核「存在性 + 重解析点属性 + realpath 落地 E 盘 + 穿透统计与目标实体逐一致」：

| # | 链接路径（原位置，程序照旧访问）| 指向（E 盘实体）| 用途 | 穿透验证 | 状态 |
|---:|---|---|---|:--:|:--:|
| 1 | `%PROJ%/data` | `E:/smart_hospital/data/rag` | RAG 资产（评测集/签名/上传/rag-raw） | 31,947 文件 / 1.39 GiB | ✅ 生效 |
| 2 | `%PROJ%/backend/app/fine_tuning/data` | `E:/smart_hospital/data/fine_tuning` | SFT 数据集与四专科图像库 | 5,623 文件 / 3.08 GiB | ✅ 生效 |
| 3 | `%PROJ%/rag-raw` | `E:/smart_hospital/data/rag/rag-raw` | ICD-11/DiseaseKG 原始语料 | 31,876 文件 / 445.48 MiB | ✅ 生效 |
| 4 | `%PROJ%/backend/app/fine_tuning/outputs` | `E:/smart_hospital/models/fine_tuned` | 微调产物回流点 | 1 文件 / 22 B | ✅ 生效 |
| 5 | `%PROJ%/backend/app/fine_tuning/model` | `E:/smart_hospital/models/base` | train.sh MODEL_PATH | 17 文件 / 15.46 GiB | ✅ 生效 |
| 6 | `%PROJ%/backend/app/fine_tuning/datasets` | `E:/smart_hospital/data/fine_tuning` | train.sh DATA_DIR | 5,623 文件 / 3.08 GiB | ✅ 生效 |
| 7 | `E:/smart_hospital/models/base/Qwen2.5-VL-7B-Instruct` | `E:/smart_hospital_offline_bundle/model/Qwen2.5-VL-7B-Instruct` | E 盘内部零拷贝 | 17 文件 / 15.46 GiB | ✅ 生效 |

**要点**：

- ①③ 两条都是「项目 `data/`」与「项目 `rag-raw/`」——C 盘原为**同级**目录，E 盘里 `rag-raw` **嵌套在** `data\rag\` 下，因此 `E:\smart_hospital\data\rag` 的 1.4 GiB 已含 rag-raw（穿透统计 31,947 文件，供 RAG 检索一次性读取）。
- ⑥`datasets` 是 `train.sh` 的 `DATA_DIR`，与 ② 指向同一 E 盘实体，两条联接共用一份数据，**不产生副本**。
- ⑦ 是 **E 盘内部零拷贝**联接：离线 bundle 自带 `MANIFEST.sha256`（3,259 条哈希）用于整包自校验，物理挪走 `bundle\model\` 会让校验失效；用 junction 让「路径可用」与「包可校验」同时成立。

## 七、端到端回归验证（证明「不影响原程序」）

| 验证项 | 方法 | 结果 |
|---|---|:--:|
| 项目环境自检 | `python scripts/check_env.py`（迁移前跑基线，迁移后跑差分）| ✅ 输出与基线**逐行一致**，rc=0 |
| 联接可解析（读）| 穿越 7 条 junction 统计文件数/字节，与 E 盘实体比对 | ✅ 7/7 完全一致 |
| 联接可写（输出回流）| 向 `outputs` 联接写探针文件，确认实体落在 E 盘且 sha256 一致 | ✅ |
| 微调数据可就位 | 核对 `datasets/sft/mix/train.jsonl`、`vision/val.jsonl`、`images/` 等 | ✅ 全部存在，不触发 `cp -r` 兜底 |
| RAG 评测集可读 | 穿透 `data/` 联接读取评测集与签名数据 | ✅ |

### 微调输出路径（`train.sh` 零改动）

| 变量 | 源码表达式 | 实际落点 |
|---|---|---|
| `MODEL_PATH` | `$BUNDLE_DIR/model/Qwen2.5-VL-7B-Instruct` | `%PROJ%\backend\app\fine_tuning\model\` → **E:`models\base`** ✅ |
| `DATA_DIR` | `$BUNDLE_DIR/datasets` | `...\fine_tuning\datasets\` → **E:`data\fine_tuning`** ✅ |
| `OUTPUT_DIR` | `$BUNDLE_DIR/outputs/sft_lora` | `...\fine_tuning\outputs\` → **E:`models\fine_tuned`** ✅ |
| `MERGED_DIR` | `$BUNDLE_DIR/outputs/merged_qwen25vl7b_sft` | 同上 → **E:`models\fine_tuned`** ✅ |
| `AWQ_DIR` | `$BUNDLE_DIR/outputs/awq4bit_qwen25vl7b_sft` | 同上 → **E:`models\fine_tuned`** ✅ |

`train.sh` 的所有路径均从**脚本所在目录**派生（`BUNDLE_DIR`），因此联接接管后自动指向 E 盘，**无需修改任何一行代码**。机房训练完成后的 LoRA / 合并权重 / AWQ 4-bit 量化产物，会经 `outputs` 联接自动回流到 **`E:\smart_hospital\models\fine_tuned\`**。

### scp 远程传输链路

- 归档 `E:\smart_hospital_offline_bundle.tar.gz`（15.86 GiB）与其 sha256 旁挂文件**均在 E 盘**，位置未变；scp 命令与之前完全一致。
- `releases\` 目录（E 盘）已就位，可直接作为后续归档的投放位，**不再占用 C 盘**。

## 八、C 盘空间去向分析（回答「为什么从 30+G 掉到 20+G」）

**结论：本项目不是主因。**

- C 盘总 300.00 GiB、已用 268.51 GiB；项目本体扣除已迁移部分后，留在 C 盘的实体只剩代码 + 少量配置。
- 本项目**可迁移的数据上限**就是本次迁走的 **4.47 GiB**（约 4.5 GiB）——与「掉十几个 G」的规模**不成比例**。

实测占用大户（只读统计，未做任何改动）：

| 位置 | 体积 | 性质 | 是否本项目 |
|---|---:|---|:--:|
| `AppData\Local\Docker` | 24.75 GiB | Docker 镜像/卷（Milvus、Attu 容器）| 间接相关（RAG 依赖）|
| `Program Files` | 33.55 GiB | 已安装程序（JetBrains / Office / VS / Docker…）| 否 |
| `AppData\Roaming` | 21.19 GiB | 软件配置与缓存（飞书 5.0 / Python 5.0 / WPS 2.5）| 否 |
| `Program Files (x86)` | 17.40 GiB | 32 位程序 | 否 |
| `Documents` | 12.98 GiB | MuMu 共享文件夹 10.0 / My Games 2.7 | 否 |
| `PycharmProjects` | 10.75 GiB | 本项目 5.5（含已迁 4.5）+ ai_work 5.1 | 部分 |
| `ProgramData` | 9.34 GiB | Microsoft / Lenovo / NI | 否 |
| `AppData\Local\Programs` | 8.84 GiB | 用户级安装程序 | 否 |
| `AppData\Local\Temp` | 6.39 GiB | 临时文件 | 否（**可清**）|
| `AppData\Local\pip` | 5.92 GiB | pip 下载缓存 | 否（**可清**）|
| `AppData\Local\Microsoft` | 5.25 GiB | 系统 / Office 数据 | 否 |
| `AppData\Local\JetBrains` | 3.77 GiB | IDE 索引缓存 | 否（可清，会重建）|

> 按你的红线，以上**均未触碰**。若后续要真正缓解 C 盘告警（缺口量级 ~10 GiB 以上），建议按序考虑：① `Temp` 清理（约 6.4 GiB，安全）② `pip cache purge`（约 5.9 GiB，安全）③ Docker 卷搬迁到 E 盘（24.75 GiB，需停容器、另行授权）。**仅第 ①②③ 项就可回收约 37 GiB。**

## 九、回滚方法（如需）

如需回退到迁移前状态：

1. 删除对应联接：对每条 junction 执行 `rmdir "<链接路径>"`（**必须用 `rmdir` 而非 `del`**；删链接不会删除 E 盘实体）。
2. 把 E 盘对应目录复制回 C 盘原位置。
3. 由于 E 盘实体全程完好，**任何一步回滚都不会丢数据**。

> 注意：C 盘那 4 项 `.migratebak_20260925_111203` 备份已永久移除，但其内容 100% 存在于 E 盘（且已 sha256 逐文件验证），故回滚数据完整。

## 十、证据链（可复核的原始产物）

| 文件 | 内容 |
|---|---|
| `logs\migrate_sha256.json` | 迁移逐文件 sha256 门禁结果 |
| `logs\final_verify_before_purge.json` | 释放前：7 联接 + E 资产 + 磁盘快照 |
| `logs\final_verify_after_purge.json` | 释放后：同上（本报告数字来源）|
| `logs\disk_before_purge.json` | 释放前 C 盘余量 |
| `_stage_b2_out.txt` / `_stage_b2_purge_out.txt` | 阶段 B 接管与释放执行日志 |
| `_regress2_out.txt` / `_regress2_post_out.txt` | 迁移前后端到端回归输出 |
| `_recycle_purge_ours.py` | 回收站**精准单删**脚本（可审计：只匹配本次备份）|

---

*本报告数字全部由 `_final_report.py` 从上述 JSON 实时采集生成，无手工填写。*
