# -*- coding: utf-8 -*-
"""SFT 数据集构建：语料 → Qwen-VL ChatML 标准格式 + 三类样例 + 8:1:1 划分 + 多任务混合配比。

三路数据（全部来自**已通过完整 14,174 条测试集去污染**的上游产物）
--------------------------------------------------------------------
1. triage 主诉分诊路由：`data/text/label_{1,3}*.decon.csv`（4 列：titles / infos / labels_*_word / labels_*）
   → 输出 `{"specialties": [...]}`，枚举值取自 `agent_config.SPECIALTY_ROUTING_LABELS`（中文四值）。
   标签归一**复用项目自己的** `normalize_specialty_keys()`（不另造映射）：
   五官科 → 眼科 + 耳鼻喉科；皮肤性病科 → 皮肤科；儿科/心内科等非四专科 → 负样本 `[]`。
   **修正（v2）**：上游把口腔/牙科主诉也标成「五官科」，整体展开会把牙科并进四专科
   —— 加 `hits_oral_gate()` 主诉关键词门，命中即判负样本。见 `docs/微调目标与数据覆盖对齐核验.md` G2。
2. consult 专科文本问诊：`data/text/consult_qa.decon.jsonl`（461,936 个干净问答对）
   → 按**项目 agent_config 的 keywords 表**对问句做规则命中，命中唯一专科 → 该专科问诊 Agent 人设；
   命中 0 个或 ≥2 个 → 全科问诊人设。这是规则伪标，非人工金标（报告中明确标注）。
3. vision 多模态图像判读：`data/meta/images_manifest.jsonl`（四专科真实图像 + 数据集标签）
   → `<image>` 占位符 + 多轮 messages；结论由**数据集标签**经 `LABEL_TAXONOMY` 映射为中文表述，
   不臆造影像学细节（报告中明确标注为标签驱动）。
   **阶段0（v3）**：清单换用 `images_manifest.v3.jsonl`（`--manifest` 指定），
   该版本由 `tools/vision_retrain/export_images_v3.py` 从本地上游 parquet 全量导出，
   并新增 `group_id` / `group_kind` 两个字段（patient_id / lesion_id），供分组切分与泄漏审计。

划分与混合
----------
- **triage / consult**：每类先独立做**分层 8:1:1**（分层键 = 标签/专科，seed 42），
  保证 val/test 与 train 同分布。
- **vision**：改为**按组切分**（`split_grouped`）。分组键来自清单的 `group_id`：
  眼科 = `patient_id`（ODIR 每位患者左右眼各一张，3,358 人 / 6,392 图），
  皮肤科 = `lesion_id`（HAM10000 同病灶可多图）；骨科/耳鼻喉上游无标识 →
  `group_kind=none`，退化为「每条自成一組」（等价于按条切分）。
  这样同一患者的双眼、同一病灶的多张图**必然落在同一划分**。
  v2 用标签分层切分，实测眼科 val 泄漏 20.0% / test 22.5%（hypertension 的 val 达 70.0%）。
- **vision 的 val/test 每类下限**由 `--vision-val-min` / `--vision-test-min` 控制（默认 30，
  v2 为 10）；单侧上限 `n//3`，保证小类不会把 train 吃空，未达下限的类会在报告里列出。
- 混合集从各任务的 train/val/test **分别**抽取，杜绝跨划分泄漏。
- 目标配比 vision : triage : consult = 2 : 4 : 4（可由 `--mix-ratios` 覆盖）；某任务可用量不足时，
  缺口按比例回补给其他任务，实际配比写入报告。

用法
----
    python build_sft_dataset.py                      # 全流程（含样例与报告）
    python build_sft_dataset.py --manifest images_manifest.v3.jsonl --max-per-task 500000
    python build_sft_dataset.py --vision-group-split off        # 退回标签分层（仅排障用）
    python build_sft_dataset.py --mix-total 24000    # 指定混合集 train 总量
    python build_sft_dataset.py --no-split           # 只做格式转换与样例
    python build_sft_dataset.py --verify             # 校验产物（计数/格式/无泄漏/组无跨划分）
输出：`data/sft/{triage,consult,vision}/{train,val,test}.jsonl`、`data/sft/mix/*.jsonl`、
`data/sft/samples/*_sample.json`、`data/meta/sft_report.json`。
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

FT_ROOT = Path(__file__).resolve().parents[1]
PROJ_ROOT = FT_ROOT.parents[2]              # backend/app/fine_tuning → 项目根
TEXT_DIR = FT_ROOT / "data" / "text"
META_DIR = FT_ROOT / "data" / "meta"
SFT_DIR = FT_ROOT / "data" / "sft"
IMAGES_MANIFEST = META_DIR / "images_manifest.jsonl"   # 默认（v2）；可用 --manifest 覆盖
#: 阶段0 产出的带分组标识清单（patient_id/lesion_id）；vision 分组切分依赖它
IMAGES_MANIFEST_V3 = META_DIR / "images_manifest.v3.jsonl"


def resolve_manifest(spec: str | None) -> Path:
    """清单路径解析：空 → 默认；不含分隔符 → 视作 META_DIR 下的文件名。"""
    if not spec:
        return IMAGES_MANIFEST
    p = Path(spec)
    return p if p.is_absolute() or p.parent != Path(".") else (META_DIR / p)


TRIAGE_SOURCES = ["label_3_train.decon.csv", "label_1_train.decon.csv",
                  "label_3_verylite_train.decon.csv", "label_1_verylite_train.decon.csv",
                  "label_1_lite_train.decon.csv"]
CONSULT_SOURCE = "consult_qa.decon.jsonl"

# ---------------------------------------------------------------- 项目配置复用
def load_agent_config():
    """复用项目自身的专科声明与归一函数（单一事实来源），失败则降级为内置最小表。

    注意：必须先把模块注册进 `sys.modules` 再 exec_module——Python 3.13 的
    dataclasses 会用 `sys.modules[cls.__module__].__dict__` 解析类型注解别名，
    未注册时抛 `AttributeError: 'NoneType' object has no attribute '__dict__'`。
    """
    p = PROJ_ROOT / "backend" / "app" / "config" / "agent_config.py"
    try:
        spec = importlib.util.spec_from_file_location("_proj_agent_config", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, f"imported:{p}"
    except Exception as e:
        sys.modules.pop("_proj_agent_config", None)
        class _Fallback:                                    # pragma: no cover
            SPECIALTY_ROUTING_LABELS = ("眼科", "耳鼻喉科", "骨科", "皮肤科")
            SPECIALTY_BY_KEY = {k: None for k in
                                ("ophthalmology", "ent", "orthopedics", "dermatology")}
            SPECIALTY_ALIASES = {"皮肤科": "dermatology", "骨科": "orthopedics",
                                 "耳鼻喉科": "ent", "眼科": "ophthalmology",
                                 "皮肤性病科": "dermatology", "耳鼻咽喉科": "ent"}
            SPECIALTY_MULTI_ALIASES = {"五官科": ("ophthalmology", "ent")}
            SPECIALTIES = ()

            @staticmethod
            def normalize_specialty_keys(value):
                t = str(value or "").strip()
                if t in _Fallback.SPECIALTY_ALIASES:
                    return [_Fallback.SPECIALTY_ALIASES[t]]
                if t in _Fallback.SPECIALTY_MULTI_ALIASES:
                    return list(_Fallback.SPECIALTY_MULTI_ALIASES[t])
                return []

        return _Fallback, f"fallback(import failed: {type(e).__name__}: {e})"


AGENT_CFG, CFG_SOURCE = load_agent_config()
ROUTING_LABELS = list(getattr(AGENT_CFG, "SPECIALTY_ROUTING_LABELS",
                              ("眼科", "耳鼻喉科", "骨科", "皮肤科")))
KEY2CN = {}
for _s in getattr(AGENT_CFG, "SPECIALTIES", ()) or ():
    KEY2CN[_s.key] = _s.name
KEY2CN.setdefault("ophthalmology", "眼科")
KEY2CN.setdefault("ent", "耳鼻喉科")
KEY2CN.setdefault("orthopedics", "骨科")
KEY2CN.setdefault("dermatology", "皮肤科")
CN2KEY = {v: k for k, v in KEY2CN.items()}

SPEC_DOMAIN = {getattr(s, "key", ""): (getattr(s, "domain", ""),
                                       tuple(getattr(s, "capabilities", ()) or ()),
                                       tuple(getattr(s, "focus_questions", ()) or ()))
               for s in (getattr(AGENT_CFG, "SPECIALTIES", ()) or ())}
SPEC_KEYWORDS = {getattr(s, "key", ""): tuple(getattr(s, "keywords", ()) or ())
                 for s in (getattr(AGENT_CFG, "SPECIALTIES", ()) or ())}

# ---------------------------------------------------------------- 专病名映射（方案 A）
TAXONOMY_SRC = FT_ROOT / "configs" / "specialty_taxonomy.py"


def load_taxonomy():
    """加载「专病名 → 四专科」确定性映射表。

    上游 `label_3*.decon.csv` 的标签是专病名（湿疹 / 拇外翻 / 鼻炎 …），
    `agent_config.normalize_specialty_keys()` 只覆盖大科名（皮肤性病科 / 五官科 …），
    故需本表补位，否则 label_3 的 18 万余行全部落入负样本。

    导入失败时降级为空表——此时行为与改造前一致（专病名进负样本），
    并在报告与终端明确报出降级原因，不会静默当作映射成功。
    """
    try:
        spec = importlib.util.spec_from_file_location("_ft_specialty_taxonomy", TAXONOMY_SRC)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, f"imported:{TAXONOMY_SRC}"
    except Exception as e:
        sys.modules.pop("_ft_specialty_taxonomy", None)

        class _Empty:                                       # pragma: no cover
            DISEASE_TO_SPECIALTY: dict = {}
            NON_SPECIALTY_DISEASES: frozenset = frozenset()

            @staticmethod
            def map_disease_keys(name):
                return []

            @staticmethod
            def is_registered(name):
                return False

            @staticmethod
            def all_registered():
                return frozenset()

        return _Empty, f"fallback(import failed: {type(e).__name__}: {e})"


TAXONOMY, TAXONOMY_SOURCE = load_taxonomy()


def alias_hit(value: object) -> bool:
    """大科名别名（项目 agent_config）是否直接命中。"""
    try:
        return bool(AGENT_CFG.normalize_specialty_keys(str(value or "").strip()))
    except Exception:
        return False


#: 「五官科」错标门：上游 `label_1*.decon.csv` 把口腔/牙科主诉也标成大科「五官科」，
#: 而项目 `agent_config.normalize_specialty_keys()` 将「五官科」整体展开为
#: `(ophthalmology, ent)` —— 于是牙科主诉被贴上 `["耳鼻喉科","眼科"]`，成为四专科
#: 正样本里的噪声。这里用主诉关键词做**确定性门**：命中即判非四专科（负样本 `[]`）。
#: 词表取自 `docs/微调目标与数据覆盖对齐核验.md`（G2 节）**逐字一致**，不自行扩充。
ORAL_GATE_LABEL = "五官科"
ORAL_GATE_KEYWORDS = (
    # ① 文档 9 词：`docs/微调目标与数据覆盖对齐核验.md` G2 节的原表，逐字一致，
    #    便于与该文的 463 / 406 实测数字交叉核对。
    "牙齿", "拔牙", "龋齿", "智齿", "牙周", "正畸", "蛀牙", "牙疼", "牙龈",
    # ② 同族高精度扩充：实测边际覆盖 + 抽样人眼判精度后加入（见下方不纳入清单）。
    "门牙", "牙痛", "牙医", "洗牙", "补牙", "镶牙", "种牙", "牙根", "牙床",
    "牙垢", "牙石", "牙套", "牙槽", "牙科", "磨牙", "虫牙", "牙髓", "根管", "口腔",
)
#: 已评估但**不纳入**的候选词 —— 边际覆盖都不小，但抽样精度不合格，命中的是被上游
#: 一并标成「五官科」的内科/中医/耳鼻喉主诉，纳入会把真样本误判成负样本：
#:   "口臭"(380)  样例「口苦、口臭、便秘、乳房压痛…痛经、宫寒」→ 内科/中医
#:   "舌头"(1033) "舌根"(113) "舌苔"(257) → 多次出现在咽部/中医主诉
#:   "颌"(98)     样例「上颌窦囊肿，筛窦炎，中隔偏曲」→ 耳鼻喉
#:   "腮腺"(6) "咬合"(44) "嘴唇"(530) "唇炎"(60) → 与皮肤科/耳鼻喉边界重叠
#:   "牙关"(1)    样例「浑身抽搐僵硬，牙关紧咬」→ 神经内科急症
#: 结论：本门先求**高精度**（宁漏勿错），漏掉的 1.6 万行仍以原标签留在正样本里，
#: 属已知残留，写入报告而不静默。


def hits_oral_gate(value: object, complaint: str = "") -> bool:
    """标签为「五官科」且主诉命中牙科/口腔词 → True（应判为非四专科）。"""
    return (str(value or "").strip() == ORAL_GATE_LABEL
            and any(kw in (complaint or "") for kw in ORAL_GATE_KEYWORDS))


def norm_keys(value: object, complaint: str = "") -> list[str]:
    """标签 → 四专科 key：先走大科别名（项目口径），再回退专病映射表（方案 A）。

    `complaint`（主诉文本）只用于修正上游大科标签粒度过粗导致的错标，见
    `hits_oral_gate()`；不传时行为与加门前完全一致。
    """
    t = str(value or "").strip()
    if hits_oral_gate(t, complaint):
        return []
    keys = []
    try:
        keys = list(AGENT_CFG.normalize_specialty_keys(t))
    except Exception:
        keys = []
    if not keys:
        keys = list(TAXONOMY.map_disease_keys(t))
    # 只保留四专科内的 key，顺序固定，保证可复现
    order = ["dermatology", "orthopedics", "ent", "ophthalmology"]
    return [k for k in order if k in set(keys)]


# ---------------------------------------------------------------- 图像标签语汇表
#: (专科, 标签 slug) → (中文判读结论, 要点句, 建议句)
#: 仅做「数据集标签 → 中文表述」的确定性映射，不补充影像学描述（避免臆造）。
LABEL_TAXONOMY: dict[tuple[str, str], tuple[str, str, str]] = {
    # ---- 耳鼻喉科（耳镜）----
    ("ent", "chronic_otitis_media"): (
        "慢性中耳炎", "耳镜下见鼓膜增厚、色泽晦暗，伴或不伴穿孔/中耳积液征象。",
        "建议耳鼻喉科就诊，完善耳内镜与纯音听阈检查评估听力。"),
    ("ent", "myringosclerosis"): (
        "鼓膜硬化", "耳镜下见鼓膜表面灰白色钙化斑片。",
        "多为既往中耳炎后遗改变，建议耳鼻喉科随访听力情况。"),
    ("ent", "earwax_plug"): (
        "耵聍栓塞", "耳镜下见外耳道耵聍块堵塞。",
        "建议耳鼻喉科行耵聍取出，勿自行掏挖以免损伤外耳道。"),
    ("ent", "normal"): (
        "未见明显异常", "耳镜下鼓膜形态、色泽大致正常。",
        "如仍伴耳部症状，建议结合症状进一步就诊评估。"),
    # ---- 皮肤科（HAM10000 皮肤镜 7 类）----
    ("skin", "actinic_keratoses"): (
        "光化性角化病（癌前病变倾向）", "皮肤镜下见角化性、红斑样病变，与长期日晒相关。",
        "建议皮肤科面诊评估，必要时行病理检查。"),
    ("skin", "basal_cell_carcinoma"): (
        "基底细胞癌（高度怀疑）", "皮肤镜下见珍珠样隆起、毛细血管扩张等特征。",
        "建议尽快皮肤科就诊，行皮肤镜复核及病理活检。"),
    ("skin", "benign_keratosis_like_lesions"): (
        "良性角化病（脂溢性角化倾向）", "皮肤镜下见边界清楚、表面角化性病变。",
        "多为良性，建议皮肤科随访观察形态变化。"),
    ("skin", "benign_keratosis_like"): (            # 兼容旧命名
        "良性角化病（脂溢性角化倾向）", "皮肤镜下见边界清楚、表面角化性病变。",
        "多为良性，建议皮肤科随访观察形态变化。"),
    ("skin", "dermatofibroma"): (
        "皮肤纤维瘤（倾向）", "皮肤镜下见中央瘢痕样白斑伴周边色素网。",
        "多为良性结节，建议皮肤科随访，短期内增大需面诊。"),
    ("skin", "melanoma"): (
        "黑色素瘤（高度怀疑）", "皮肤镜下见不对称色素模式、蓝白幕或多色不均。",
        "属高风险病变，建议立即皮肤科就诊，尽早切除活检。"),
    ("skin", "melanocytic_nevus"): (
        "色素痣（黑素细胞痣）", "皮肤镜下见对称色素网，边界规则。",
        "建议定期自检形态变化，出现不对称/颜色不均时面诊。"),
    ("skin", "melanocytic_nevi"): (                 # 清单实际落盘 slug（HAM10000 原标签拼写）
        "色素痣（黑素细胞痣）", "皮肤镜下见对称色素网，边界规则。",
        "建议定期自检形态变化，出现不对称/颜色不均时面诊。"),
    ("skin", "vascular_lesions"): (
        "血管性病变", "皮肤镜下见红色至紫红色腔隙样结构。",
        "多为良性，建议皮肤科随访，出血或快速增大需面诊。"),
    # ---- 眼科（ODIR 眼底 8 类）----
    ("eye", "normal"): (
        "眼底未见明显异常", "眼底彩照视盘、黄斑、血管走行大致正常。",
        "建议保持定期眼科检查，出现视物变形/视力下降及时就诊。"),
    ("eye", "diabetes"): (
        "糖尿病视网膜病变（倾向）", "眼底彩照见微血管瘤、点片状出血或渗出等表现。",
        "建议眼科散瞳眼底检查，并严格控制血糖、血压、血脂。"),
    ("eye", "glaucoma"): (
        "青光眼性视神经改变（倾向）", "眼底彩照见视杯扩大、杯盘比增大等表现。",
        "建议眼科完善眼压、视野与 OCT 检查，遵医嘱随访。"),
    ("eye", "cataract"): (
        "白内障（倾向）", "眼底像清晰度下降，符合屈光介质混浊表现。",
        "建议眼科裂隙灯检查评估晶状体混浊程度。"),
    ("eye", "age_related_macular_degeneration"): (
        "年龄相关性黄斑变性（倾向）", "眼底彩照黄斑区见玻璃膜疣/色素改变等表现。",
        "建议眼科 OCT 检查，出现视物变形请尽快就诊。"),
    ("eye", "amd"): (                               # 兼容旧命名
        "年龄相关性黄斑变性（倾向）", "眼底彩照黄斑区见玻璃膜疣/色素改变等表现。",
        "建议眼科 OCT 检查，出现视物变形请尽快就诊。"),
    ("eye", "hypertension"): (
        "高血压性视网膜改变（倾向）", "眼底见动脉变细、动静脉交叉压迫等表现。",
        "建议监测血压并眼科随访，控制血压是核心。"),
    ("eye", "pathological_myopia"): (
        "高度近视眼底改变（倾向）", "眼底见豹纹状改变、视盘旁萎缩弧等表现。",
        "建议避免剧烈撞击运动，定期散瞳眼底检查。"),
    ("eye", "myopia"): (                            # 兼容旧命名
        "高度近视眼底改变（倾向）", "眼底见豹纹状改变、视盘旁萎缩弧等表现。",
        "建议避免剧烈撞击运动，定期散瞳眼底检查。"),
    ("eye", "other_diseases_abnormalities"): (
        "眼底异常（其他）", "眼底彩照见非上述典型类别的异常表现。",
        "建议眼科面诊进一步明确诊断。"),
    ("eye", "other"): (                             # 兼容旧命名
        "眼底异常（其他）", "眼底彩照见非上述典型类别的异常表现。",
        "建议眼科面诊进一步明确诊断。"),
    # ---- 骨科（MURA 上肢 X 光）----
    ("ortho", "normal"): (
        "未见明显异常", "X 线片骨皮质连续、关节间隙大致正常。",
        "如疼痛持续，建议骨科面诊并结合查体进一步评估。"),
    ("ortho", "abnormal"): (
        # 修正（v2）：原文本「X 线片见骨/关节异常征象（MURA 标注为 abnormal）。」把数据集
        # 标注来源写进了答案 —— 属标注口径泄漏，模型会学着复述「MURA 标注为 …」而不是
        # 给出影像学所见。去掉标注后缀，只留影像学表述。
        "存在异常征象", "X 线片见骨/关节异常征象。",
        "建议骨科面诊，必要时完善 CT/MRI 进一步评估。"),
    ("ortho", "fracture"): (
        # 同类问题一并清理；该条当前**不可达**（images_manifest.jsonl 的 ortho 只有
        # normal/abnormal 两类，已核验 400+400），改动对本数据集零影响。
        "骨折（可见骨折线）", "X 线片见骨皮质中断/骨折线。",
        "建议骨科急诊处理，注意制动、避免负重。"),
    ("ortho", "no_fracture"): (
        "未见明确骨折", "X 线片未见明确骨折线。",
        "如局部肿痛明显，建议复查 X 线或结合 CT 排除隐匿性骨折。"),
}
VISION_QUESTION = {
    "ent": "请判读这张耳镜图像，说明主要所见与初步印象，并给出后续就诊建议。",
    "skin": "请判读这张皮肤镜图像，说明主要所见与初步印象，并给出后续就诊建议。",
    "eye": "请判读这张眼底彩色照相，说明主要所见与初步印象，并给出后续就诊建议。",
    "ortho": "请判读这张骨关节 X 线片，说明主要所见与初步印象，并给出后续就诊建议。",
}
VISION_SYSTEM = ("你是{cn}辅助判读模型，仅输出结构化 JSON。你要说明影像所见、给出初步印象"
                 "（不替代临床诊断）与就诊建议；不得编造影像中不存在的征象。")

# ---------------------------------------------------------------- 提示词
TRIAGE_SYSTEM = (
    "你是医疗分诊路由模型。请判断患者主诉最可能属于以下哪个专科，并只输出 JSON。\n"
    "可选专科：{labels}。\n"
    "专科说明：{desc}\n"
    "输出格式：{{\"specialties\": [\"专科名\", ...]}}\n"
    "规则：1) 不属于上述四专科时输出空数组；2) 可能涉及多个专科时全部列出；"
    "3) 不得输出 JSON 以外的任何内容。"
)
#: triage 样本 user 侧固定前缀；泄漏断言按同一常量剥离，两处共用避免规则漂移
TRIAGE_USER_PREFIX = "患者主诉："
CONSULT_SYSTEM_SPEC = (
    "你是{cn}在线问诊助手（覆盖范围：{domain}）。"
    "请基于患者描述给出通俗、审慎的医学解释与就医建议；"
    "信息不足时应追问重点问题（如：{focus}）；"
    "不得给出明确诊断或处方剂量，遇到急症征象应提示立即就医。"
)
CONSULT_SYSTEM_GENERAL = (
    "你是全科在线问诊助手。请基于患者描述给出通俗、审慎的医学解释与就医建议；"
    "信息不足时应追问关键细节；不得给出明确诊断或处方剂量，遇到急症征象应提示立即就医。"
)


def build_triage_system() -> str:
    desc = "；".join(
        f"{KEY2CN[k]}：{SPEC_DOMAIN.get(k, ('', (), ()))[0] or '相关疾病'}"
        f"（{'、'.join(SPEC_DOMAIN.get(k, ('', (), ()))[1][:6])}）"
        for k in ("dermatology", "orthopedics", "ent", "ophthalmology"))
    return TRIAGE_SYSTEM.format(labels="、".join(ROUTING_LABELS), desc=desc)


def consult_system_for(key: str) -> str:
    if not key or key not in KEY2CN:
        return CONSULT_SYSTEM_GENERAL
    domain, caps, focus = SPEC_DOMAIN.get(key, ("", (), ()))
    return CONSULT_SYSTEM_SPEC.format(cn=KEY2CN[key], domain=domain or "相关疾病",
                                      focus="、".join(focus) or "症状持续时间、诱因、伴随症状")


# ---------------------------------------------------------------- 读入三路语料
def pick_label_col(header: list[str]) -> str | None:
    for c in header:
        if c.endswith("_word") and "label" in c:
            return c
    for c in header:
        if "label" in c and not c.endswith("_word"):
            return c
    return None


def read_triage() -> tuple[list[dict], list[dict]]:
    """返回 (正样本, 负样本)；负样本 = 归一后不属于四专科的主诉。"""
    pos, neg, stat = [], [], []
    for fn in TRIAGE_SOURCES:
        p = TEXT_DIR / fn
        if not p.exists():
            stat.append({"file": fn, "skipped": "不存在"})
            continue
        with open(p, encoding="utf-8-sig", newline="") as fh:
            r = csv.DictReader(fh)
            col = pick_label_col(list(r.fieldnames or []))
            if not col:
                stat.append({"file": fn, "skipped": "未找到标签列"})
                continue
            n_pos = n_neg = 0
            via: Counter = Counter()
            for i, row in enumerate(r):
                raw_label = (row.get(col) or "").strip()
                titles = (row.get("titles") or "").strip()
                infos = (row.get("infos") or "").strip()
                complaint = infos or titles
                if len(complaint) < 6:          # 过短主诉无信息量
                    continue
                # complaint 必须先于本行算出：norm_keys 用它做「五官科 × 牙科」错标门
                keys = norm_keys(raw_label, complaint)
                gated = hits_oral_gate(raw_label, complaint)
                rec = {"complaint": complaint, "title": titles, "label_raw": raw_label,
                       "keys": keys, "source": fn, "row": i}
                if keys:
                    pos.append(rec)
                    n_pos += 1
                    via["alias" if alias_hit(raw_label) else "disease_map"] += 1
                else:
                    neg.append(rec)
                    n_neg += 1
                    if gated:
                        via["oral_gate"] += 1
                    elif not TAXONOMY.is_registered(raw_label):
                        via["unregistered_label"] += 1
            stat.append({"file": fn, "label_col": col, "positive": n_pos, "negative": n_neg,
                         "positive_via": dict(via)})
    return pos, neg, stat


def read_consult() -> tuple[list[dict], dict]:
    p = TEXT_DIR / CONSULT_SOURCE
    if not p.exists():
        return [], {"skipped": "consult 语料不存在"}
    out, hit = [], Counter()
    with open(p, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            q, a = (d.get("q") or "").strip(), (d.get("a") or "").strip()
            if len(q) < 6 or len(a) < 8:
                continue
            keys = [k for k, kws in SPEC_KEYWORDS.items() if kws and any(kw in q for kw in kws)]
            key = keys[0] if len(keys) == 1 else ""      # 命中唯一专科才打专科标
            hit[key or "_general"] += 1
            out.append({"q": q, "a": a, "keys": [key] if key else [],
                        "source": d.get("src", CONSULT_SOURCE), "row": i,
                        "specialty": key or "_general"})
    return out, {"rows": len(out), "by_specialty": dict(hit.most_common())}


def read_vision(manifest_path: Path | None = None) -> tuple[list[dict], dict]:
    """读图像清单。`group_id`/`group_kind` 若存在会**原样透传**，供分组切分使用。"""
    path = Path(manifest_path) if manifest_path else IMAGES_MANIFEST
    if not path.exists():
        return [], {"skipped": f"{path} 不存在"}
    out, unknown = [], Counter()
    gkind = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        spec = d.get("specialty")
        slug_lab = (d.get("label") or "").lower().replace(" ", "_").replace("-", "_")
        tax = LABEL_TAXONOMY.get((spec, slug_lab))
        if tax is None:
            unknown[f"{spec}:{slug_lab}"] += 1
            continue
        gkind[d.get("group_kind") or "none"] += 1
        out.append({**d, "label_slug": slug_lab, "impression": tax[0],
                    "findings": tax[1], "advice": tax[2]})
    return out, {"rows": len(out), "unmapped_labels": dict(unknown.most_common()),
                 "manifest": str(path), "group_kind_counts": dict(gkind),
                 "grouped_rows": sum(v for k, v in gkind.items() if k != "none")}


# ---------------------------------------------------------------- 转 ChatML
def mk(mid: str, messages: list[dict], images: list[str], extra: dict) -> dict:
    return {"id": mid, "messages": messages, "images": images, **extra}


def to_triage(rec: dict, i: int, system: str) -> dict:
    ans = json.dumps({"specialties": [KEY2CN[k] for k in rec["keys"]]}, ensure_ascii=False)
    return mk(f"triage-{i:07d}",
              [{"role": "system", "content": system},
               {"role": "user", "content": f"{TRIAGE_USER_PREFIX}{rec['complaint']}"},
               {"role": "assistant", "content": ans}],
              [], {"task": "triage", "labels": [KEY2CN[k] for k in rec["keys"]],
                  "label_raw": rec["label_raw"], "source": rec["source"],
                  "negative": not rec["keys"]})


def to_consult(rec: dict, i: int) -> dict:
    key = rec["keys"][0] if rec["keys"] else ""
    return mk(f"consult-{i:07d}",
              [{"role": "system", "content": consult_system_for(key)},
               {"role": "user", "content": rec["q"]},
               {"role": "assistant", "content": rec["a"]}],
              [], {"task": "consult", "specialty": key or "general",
                  "source": rec["source"]})


def to_vision(rec: dict, i: int) -> dict:
    spec = rec["specialty"]
    ans = json.dumps({"modality": rec["specialty_cn"], "findings": rec["findings"],
                      "impression": rec["impression"], "advice": rec["advice"]},
                     ensure_ascii=False)
    return mk(f"vision-{i:07d}",
              [{"role": "system", "content": VISION_SYSTEM.format(cn=rec["specialty_cn"])},
               {"role": "user",
                "content": f"<image>\n{VISION_QUESTION.get(spec, VISION_QUESTION['skin'])}"},
               {"role": "assistant", "content": ans}],
              [rec["path"].replace("\\", "/")],
              {"task": "vision", "specialty": spec, "label": rec["label"],
               "source": rec["source_dataset"], "sha1": rec["sha1"],
               # 分组标识随样本落盘：既供切分使用，也让产物自带可审计的泄漏判据
               "group_id": rec.get("group_id"), "group_kind": rec.get("group_kind")})


# ---------------------------------------------------------------- 划分与混合
def split_stratified(items: list[dict], keyfn, seed=42
                     ) -> tuple[dict[str, list[dict]], dict]:
    """按 keyfn 分层打乱后 8:1:1；小层保证 val/test 至少各 1 条（n≥3 时）。"""
    rnd = random.Random(seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        buckets[str(keyfn(it))].append(it)
    out = {"train": [], "val": [], "test": []}
    layer_stat = {}
    for lab, arr in sorted(buckets.items()):
        arr = list(arr)
        rnd.shuffle(arr)
        n = len(arr)
        n_val = max(1, round(n * 0.1)) if n >= 10 else (1 if n >= 3 else 0)
        n_test = max(1, round(n * 0.1)) if n >= 10 else (1 if n >= 3 else 0)
        n_train = n - n_val - n_test
        out["train"] += arr[:n_train]
        out["val"] += arr[n_train:n_train + n_val]
        out["test"] += arr[n_train + n_val:]
        layer_stat[lab] = {"total": n, "train": n_train, "val": n_val, "test": n - n_train - n_val}
    for k in out:
        rnd.shuffle(out[k])
    return out, layer_stat


def split_grouped(items: list[dict], groupfn, keyfn, seed=42,
                  val_min: int = 30, test_min: int = 30,
                  train_floor_frac: float = 1 / 3) -> tuple[dict, dict]:
    """**按组**分层切分：同一 group_id 的全部条目整体进同一个划分。

    为什么不能用 `split_stratified`：那里是「先按标签分层 → 层内打乱 → 8:1:1」，
    同一患者的左右眼若标签不同就落进不同层、再各自被打散到不同划分。v2 实测
    眼科 val 泄漏 20.0% / test 22.5%（hypertension 的 val 泄漏 70.0%）即由此而来。
    这里把**组当作切分的最小单位**：标签只用于计算每类配额，不参与决定条目归属。

    每类配额：
        cap[L] = max(1, floor(n[L] * train_floor_frac))         # 单侧上限，防 train 被吃空
        q[L]   = min(max(floor_min, round(n[L] * 0.1)), cap[L]) # 10% 比例 + 下限保底
    小类（ODIR hypertension 仅 128 张）会被下限抬到 30、train 相应缩到约 53%——
    这是**有意的取舍**：评估样本量不足就无法判定改进；实际值逐类写进报告。

    返回 ({"train": [...], "val": [...], "test": [...]}, 统计 dict)。
    """
    rnd = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[str(groupfn(it))].append(it)
    glabs: dict[str, Counter] = {g: Counter(str(keyfn(r)) for r in rs)
                                 for g, rs in groups.items()}
    cls_total: Counter = Counter(str(keyfn(r)) for r in items)

    def quota(floor_min: int) -> dict[str, int]:
        out = {}
        for lab, n in cls_total.items():
            cap = max(1, int(n * train_floor_frac))
            out[lab] = min(max(floor_min, round(n * 0.1)), cap)
        return out

    val_q, test_q = quota(val_min), quota(test_min)
    # 组顺序：① 纯标签组优先（不把别类顺带带进该划分）② 组越小越优先（少超配额）
    #          ③ 组名稳定序（保证可复现）
    gorder = sorted(groups, key=lambda g: (len(glabs[g]) > 1,
                                           sum(glabs[g].values()), g))
    # 稀有类优先：它们可选组最少，先挑才不至于被大类占光
    cls_order = sorted(cls_total, key=lambda L: (cls_total[L], L))

    assigned: dict[str, str] = {}
    counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    unreached: dict[str, dict] = {}
    for split, q in (("val", val_q), ("test", test_q)):
        for lab in cls_order:
            target = q[lab]
            for g in gorder:
                if counts[split][lab] >= target:
                    break
                if g in assigned or lab not in glabs[g]:
                    continue
                assigned[g] = split
                counts[split] += glabs[g]
            if counts[split][lab] < target:          # 组不够 / 组太大 → 如实记录缺口
                unreached.setdefault(lab, {})[split] = {"target": target,
                                                        "got": counts[split][lab]}
    for g in gorder:                                 # 剩余组全部进 train
        if g not in assigned:
            assigned[g] = "train"
            counts["train"] += glabs[g]

    # 硬自检：同组条目必须落在同一划分（这是本函数存在的全部理由）
    g2s: dict[str, set] = defaultdict(set)
    for it in items:
        g = str(groupfn(it))
        g2s[g].add(assigned[g])
    cross = sorted(g for g, s in g2s.items() if len(s) > 1)
    if cross:
        raise RuntimeError(f"分组切分自检失败：{len(cross)} 个组跨划分，样例 {cross[:3]}")

    out = {"train": [], "val": [], "test": []}
    for g, split in assigned.items():
        out[split] += groups[g]
    for split in out:
        rnd.shuffle(out[split])

    per_class = {}
    for lab in cls_order:
        per_class[lab] = {
            "total": cls_total[lab],
            "train": counts["train"][lab], "val": counts["val"][lab],
            "test": counts["test"][lab],
            "quota_val": val_q[lab], "quota_test": test_q[lab],
            "groups": sum(1 for g, c in glabs.items() if lab in c),
        }
    stat = {
        "mode": "group",
        "n_groups": len(groups),
        "groups_by_split": dict(Counter(assigned.values())),
        "per_class": per_class,
        "unreached": unreached,
        "cross_split_groups": [],
        "val_min": val_min, "test_min": test_min,
        "train_floor_frac": train_floor_frac,
    }
    return out, stat


def sample_quota(pool: list[dict], want: int, keyfn, seed: int) -> list[dict]:
    """分层欠采样：按 keyfn 均分配额取 want 条。

    修复记录（历史缺陷）：原实现给每层**平均配额**，若某层实际条目少于配额，
    该层缺口会被静默丢弃，导致返回条数 < want（例如 triage 的稀有组合层
    "耳鼻喉科+眼科" 只有 600 条，却按 1/6 配额分摊）。表现是混合集 val 该拿
    960 条只拿到 862 条，进而触发缺口回补、把总量撑爆。
    现改为两轮：① 按均分配额取；② 轮转补齐，直到凑满 want 或池子取尽。
    保证返回值 = min(want, len(pool))，且结果对 seed 完全可复现。
    """
    if want >= len(pool):
        return list(pool)
    rnd = random.Random(seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for it in pool:
        buckets[str(keyfn(it))].append(it)
    labels = sorted(buckets)
    for lab in labels:                      # 每层先独立打乱，保证可复现
        rnd.shuffle(buckets[lab])
    base, rem = divmod(want, len(labels))
    quota = {lab: base + (1 if i < rem else 0) for i, lab in enumerate(labels)}
    out: list[dict] = []
    cursor: dict[str, int] = {}
    for lab in labels:                      # 第 1 轮：按配额取
        take = min(quota[lab], len(buckets[lab]))
        out += buckets[lab][:take]
        cursor[lab] = take
    while len(out) < want:                  # 第 2 轮：轮转补齐
        progressed = False
        for lab in labels:
            if len(out) >= want:
                break
            if cursor[lab] < len(buckets[lab]):
                out.append(buckets[lab][cursor[lab]])
                cursor[lab] += 1
                progressed = True
        if not progressed:
            break
    rnd.shuffle(out)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dump(records: dict[str, dict[str, list[dict]]], name: str) -> dict:
    cnt = {}
    for split, rows in records[name].items():
        write_jsonl(SFT_DIR / name / f"{split}.jsonl", rows)
        cnt[split] = len(rows)
    return cnt


# ---------------------------------------------------------------- 泄漏断言（门 2）
GUARD_PATH = PROJ_ROOT / "scripts" / "finetune_guard.py"


def load_guard():
    """载入项目门 2 守卫 `scripts/finetune_guard.py`。

    指纹口径（完整 14,174 测试集 / NFKC 归一 / user_text 拼接规则）在守卫里实现，
    本脚本直接调用而不另写一套，避免两套口径各自演化。
    """
    try:
        spec = importlib.util.spec_from_file_location("_proj_finetune_guard", GUARD_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, f"imported:{GUARD_PATH}"
    except Exception as e:
        sys.modules.pop("_proj_finetune_guard", None)
        return None, f"unavailable({type(e).__name__}: {e})"


def assert_sft_no_leak(guard, jsonl_paths: list[Path]) -> dict:
    """对 SFT 产物做评测集泄漏断言：命中即抛 GuardError。

    检查范围：每条样本 **user 侧文本**（triage 主诉、consult 患者问句、vision 提问），
    剥离构建时使用的固定前缀后再按守卫的 NFKC 归一取指纹，与评测集三张指纹表
    （joined / title / desc）做**精确比对**。

    未覆盖范围（已在报告中标注）：assistant 侧为模型答案或标签驱动 JSON，
    长度远超评测集单条文本，精确指纹比对对其不适用；该侧由 decontaminate.py
    的去污染环节负责（问答语料按问句剔除 15,029 条、回答侧 0 命中）。
    """
    s_join, s_title, s_desc, n_eval = guard.build_eval_fingerprints()
    scanned = hit_rows = 0
    hits: list[dict] = []
    for p in jsonl_paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            text = next((m.get("content") or "" for m in d.get("messages", [])
                         if m.get("role") == "user"), "")
            if text.startswith(TRIAGE_USER_PREFIX):
                text = text[len(TRIAGE_USER_PREFIX):]
            text = text.replace("<image>", "").strip()
            if not text:
                continue
            scanned += 1
            t = guard.norm(text)
            sid = s_join.get(t) or s_title.get(t) or s_desc.get(t)
            if sid:
                hit_rows += 1
                if len(hits) < 20:
                    hits.append({"file": p.name, "id": d.get("id"),
                                 "sample_id": sid, "text": text[:80]})
    if hit_rows:
        raise guard.GuardError(
            f"SFT 产物泄漏断言失败：{hit_rows}/{scanned} 条 user 文本与评测集"
            f"（{guard.scope_desc()}，{n_eval} 条）完全一致，样例："
            + json.dumps(hits[:5], ensure_ascii=False))
    return {"scanned": scanned, "hit_rows": hit_rows, "eval_samples": n_eval,
            "scope": guard.scope_desc(), "hits": hits}


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SFT 数据集构建（ChatML + 8:1:1 + 多任务混合）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mix-total", type=int, default=24000, help="混合集 train 总量")
    ap.add_argument("--mix-ratios", default="vision:2,consult:4,triage:4")
    ap.add_argument("--neg-ratio", type=float, default=0.15,
                    help="triage 负样本（非四专科）占正样本比例上限")
    ap.add_argument("--max-per-task", type=int, default=200000,
                    help="单任务进入划分池的上限（控制内存与文件体积）")
    ap.add_argument("--manifest", default="",
                    help="图像清单（默认 images_manifest.jsonl；"
                         "阶段0 产出的带分组标识版本为 images_manifest.v3.jsonl）")
    ap.add_argument("--vision-val-min", type=int, default=30,
                    help="vision 每类 val 样本下限（阶段0 由 10 提升到 30）")
    ap.add_argument("--vision-test-min", type=int, default=30,
                    help="vision 每类 test 样本下限")
    ap.add_argument("--vision-group-split", default="auto", choices=("auto", "on", "off"),
                    help="vision 按组(患者/病灶)切分：auto=清单带 group_id 时启用")
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)

    if args.verify:                     # 独立校验，不需要重读语料
        return verify(None, None)

    report: dict = {"config": {"seed": args.seed, "mix_total": args.mix_total,
                               "mix_ratios": args.mix_ratios, "neg_ratio": args.neg_ratio,
                               # 修正（v2）：本参数此前未写入报告，导致 v1/v2 报告 config 看似
                               # 完全一致、consult 划分却差 26 万行（v1 实为非默认值运行，事后
                               # 无法从产物反推）。补记以保证构建可审计、可复现。
                               "max_per_task": args.max_per_task,
                               # 阶段0 补记：清单来源与 vision 分组切分参数必须入册，
                               # 否则 v3 与 v2 的差异无法从产物反推（同 v2 的 max_per_task 教训）。
                               "manifest": str(resolve_manifest(args.manifest)),
                               "vision_val_min": args.vision_val_min,
                               "vision_test_min": args.vision_test_min,
                               "vision_group_split": args.vision_group_split,
                               "agent_config_source": CFG_SOURCE,
                               "taxonomy_source": TAXONOMY_SOURCE,
                               "taxonomy_summary": TAXONOMY.coverage_summary()
                               if hasattr(TAXONOMY, "coverage_summary") else {},
                               "routing_labels": ROUTING_LABELS},
                    "sources": {}, "splits": {}, "mix": {}}
    guard, guard_src = load_guard()
    report["guard"] = {"source": guard_src, "path": str(GUARD_PATH)}
    print(f"[cfg] agent_config = {CFG_SOURCE}")
    print(f"[cfg] taxonomy     = {TAXONOMY_SOURCE}")
    print(f"[cfg] 路由枚举 = {ROUTING_LABELS}")
    print(f"[guard] {guard_src}")
    if guard is None:
        report["guard"]["warning"] = "守卫不可用，泄漏断言未执行"
        print("[guard] ⚠️ 守卫不可用，本轮泄漏断言未执行（产物不得视为已通过准入）")

    # ---- 1) triage ----
    pos, neg, stat = read_triage()
    report["sources"]["triage"] = {"files": stat, "positive": len(pos), "negative": len(neg)}
    print(f"[triage] 正样本 {len(pos)} / 负样本 {len(neg)}")
    if len(pos) > args.max_per_task:
        pos = sample_quota(pos, args.max_per_task, lambda r: "+".join(r["keys"]), args.seed)
    n_neg_keep = min(len(neg), int(len(pos) * args.neg_ratio))
    neg_keep = sample_quota(neg, n_neg_keep, lambda r: r["label_raw"], args.seed) if n_neg_keep else []
    report["sources"]["triage"]["negative_kept"] = len(neg_keep)
    triage_pool = pos + neg_keep

    # ---- 2) consult ----
    cons, cstat = read_consult()
    report["sources"]["consult"] = cstat
    print(f"[consult] {cstat}")
    if len(cons) > args.max_per_task:
        cons = sample_quota(cons, args.max_per_task, lambda r: r["specialty"], args.seed)

    # ---- 3) vision ----
    vis, vstat = read_vision(resolve_manifest(args.manifest))
    report["sources"]["vision"] = vstat
    print(f"[vision] {vstat}")
    unmapped = vstat.get("unmapped_labels") or {}
    if unmapped:
        raise RuntimeError(
            f"LABEL_TAXONOMY 未覆盖清单中的 {len(unmapped)} 个标签：{list(unmapped)[:10]}。"
            "补齐 LABEL_TAXONOMY 后重跑——此项为硬失败，避免图像样本被静默丢弃。")

    # ---- 泄漏断言 A：源语料级（调用项目门 2 原生断言）----
    if guard is not None:
        src_csvs = [TEXT_DIR / fn for fn in TRIAGE_SOURCES if (TEXT_DIR / fn).exists()]
        rep_src = guard.assert_finetune_corpus(src_csvs)
        report["guard"]["source_corpora"] = [
            {"name": r["name"], "rows": r["rows"], "hit_rows": r["hit_rows"], "ok": r["ok"]}
            for r in rep_src]
        print(f"[guard] 源语料断言通过：{len(rep_src)} 份 decon.csv，全部命中 0 行")

    triage_sys = build_triage_system()
    triage_rows = [to_triage(r, i, triage_sys) for i, r in enumerate(triage_pool)]
    consult_rows = [to_consult(r, i) for i, r in enumerate(cons)]
    vision_rows = [to_vision(r, i) for i, r in enumerate(vis)]

    # ---- 样例（三类各 3 条；triage 额外给 1 条负样本示例）----
    (SFT_DIR / "samples").mkdir(parents=True, exist_ok=True)
    pick = {
        "triage": [r for r in triage_rows if not r["negative"]][:2]
                  + [r for r in triage_rows if r["negative"]][:1],
        "consult": consult_rows[:3],
        "vision": vision_rows[:3],
    }
    for name, picked in pick.items():
        (SFT_DIR / "samples" / f"{name}_sample.json").write_text(
            json.dumps(picked, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[samples] {name}: {len(picked)} 条")
    print(f"[samples] → {SFT_DIR / 'samples'}")

    if args.no_split:
        (META_DIR / "sft_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # ---- 8:1:1 划分（vision 走分组切分）----
    keyfn = {"triage": lambda r: "+".join(r["labels"]) or "NEG",
             "consult": lambda r: r["specialty"],
             "vision": lambda r: f"{r['specialty']}:{r['label']}"}
    datasets = {"triage": triage_rows, "consult": consult_rows, "vision": vision_rows}
    use_group = (args.vision_group_split == "on"
                 or (args.vision_group_split == "auto"
                     and int(vstat.get("grouped_rows") or 0) > 0))
    print(f"[split] vision 分组切分 = {use_group}"
          f"（grouped_rows={vstat.get('grouped_rows')}，"
          f"group_kind={vstat.get('group_kind_counts')}）")

    def vision_groupfn(r: dict) -> str:
        """有分组键用分组键；ortho/ent 上游无患者标识 → 退化为「每条自成一組」。"""
        gid = r.get("group_id")
        return f"{r.get('group_kind')}:{gid}" if gid else f"row:{r['id']}"

    records: dict[str, dict[str, list[dict]]] = {}
    for name, rows in datasets.items():
        if name == "vision" and use_group:
            parts, stat = split_grouped(rows, vision_groupfn, keyfn[name],
                                        seed=args.seed, val_min=args.vision_val_min,
                                        test_min=args.vision_test_min)
            records[name] = parts
            cnt = dump(records, name)
            report["splits"][name] = {"counts": cnt, "group_stat": stat}
            print(f"[split] {name}: {cnt}  组数 {stat['n_groups']}，"
                  f"组分布 {stat['groups_by_split']}，"
                  f"跨划分组 {len(stat['cross_split_groups'])}")
            for lab, d in stat["per_class"].items():
                print(f"        {lab:<40} total={d['total']:<5} train={d['train']:<5} "
                      f"val={d['val']:<4} test={d['test']:<4} "
                      f"(配额 {d['quota_val']}/{d['quota_test']}, 组 {d['groups']})")
            if stat["unreached"]:
                print(f"        [warn] 未达下限的类：{stat['unreached']}")
            continue
        parts, layer = split_stratified(rows, keyfn[name], seed=args.seed)
        records[name] = parts
        cnt = dump(records, name)
        report["splits"][name] = {"counts": cnt, "layers": layer}
        print(f"[split] {name}: {cnt}")

    # ---- 泄漏断言 B：SFT 产物级（三任务 × 三划分）----
    if guard is not None:
        sft_files = [SFT_DIR / n / f"{s}.jsonl"
                     for n in ("triage", "consult", "vision")
                     for s in ("train", "val", "test")]
        stat_b = assert_sft_no_leak(guard, sft_files)
        report["guard"]["sft_products"] = stat_b
        print(f"[guard] SFT 产物泄漏断言通过：扫描 {stat_b['scanned']} 条 user 文本，"
              f"与评测集 {stat_b['eval_samples']} 条比对命中 {stat_b['hit_rows']} 条")

    # ---- 多任务混合配比 ----
    ratio = {}
    for kv in args.mix_ratios.split(","):
        k, v = kv.split(":")
        ratio[k.strip()] = float(v)
    tot = sum(ratio.values()) or 1.0
    ratio = {k: v / tot for k, v in ratio.items()}
    print(f"[mix] 目标配比 {ratio}，train 目标 {args.mix_total}")
    target = {k: int(args.mix_total * ratio.get(k, 0)) for k in records}
    mix_parts = {"train": [], "val": [], "test": []}
    taken = {}
    for name in records:
        for split in ("train", "val", "test"):
            avail = records[name][split]
            want = target[name] if split == "train" else max(1, int(target[name] * 0.1))
            want = min(want, len(avail))
            if split == "train":
                taken[name] = want
            mix_parts[split] += sample_quota(avail, want, keyfn[name], args.seed + 7)
    # 缺口回补：某任务可用量不足（vision 常见）时，余量按比例让给还有库存的文本任务
    # 修复记录（历史缺陷）：原实现用 `sample_quota(pool, taken+step, ..., seed+11)` 重抽整批
    # 再过滤掉已入集者——两次抽样 seed 不同、几乎不重叠，"过滤"形同虚设，等于把
    # taken+step 条几乎全部追加，导致 train 实得 29116 > 目标 24000，且 triage 占比被
    # 抬到 58.8%。现改为：只在**未入集**的样本里补抽，且每轮按活跃捐赠者数均分缺口。
    deficit = args.mix_total - len(mix_parts["train"])
    if deficit > 0:
        donors = [n for n in ("triage", "consult")
                  if taken.get(n, 0) < len(records[n]["train"])]
        while deficit > 0 and donors:
            progressed = False
            share = max(1, -(-deficit // len(donors)))      # ceil(deficit / n)
            for name in list(donors):
                if deficit <= 0:
                    break
                room = len(records[name]["train"]) - taken[name]
                if room <= 0:
                    continue
                step = min(deficit, share, room)
                existing = {r["id"] for r in mix_parts["train"]}
                pool_left = [r for r in records[name]["train"] if r["id"] not in existing]
                extra = sample_quota(pool_left, step, keyfn[name], args.seed + 11)
                if extra:
                    mix_parts["train"] += extra
                    taken[name] += len(extra)
                    deficit -= len(extra)
                    progressed = True
            if not progressed:
                break
    # 总量自检：缺口回补后**不得超发**（历史缺陷：曾实得 29116 > 目标 24000）
    assert len(mix_parts["train"]) <= args.mix_total, (
        f"混合集 train 超发：实得 {len(mix_parts['train'])} > 目标 {args.mix_total}")
    if len(mix_parts["train"]) < args.mix_total:
        print(f"[mix] [warn] 全部任务库存不足，train 实得 {len(mix_parts['train'])} "
              f"< 目标 {args.mix_total}（差额 {args.mix_total - len(mix_parts['train'])}）")
    for split in mix_parts:
        random.Random(args.seed).shuffle(mix_parts[split])
        write_jsonl(SFT_DIR / "mix" / f"{split}.jsonl", mix_parts[split])

    # ---- 泄漏断言 C：混合集产物（含全部三任务抽样）----
    if guard is not None:
        mix_files = [SFT_DIR / "mix" / f"{s}.jsonl" for s in ("train", "val", "test")]
        stat_c = assert_sft_no_leak(guard, mix_files)
        report["guard"]["mix_products"] = stat_c
        print(f"[guard] 混合集泄漏断言通过：扫描 {stat_c['scanned']} 条 user 文本，"
              f"命中 {stat_c['hit_rows']} 条")

    report["mix"] = {
        "target_ratio": ratio,
        "counts": {s: len(v) for s, v in mix_parts.items()},
        "train_by_task": dict(Counter(r["task"] for r in mix_parts["train"])),
        "val_by_task": dict(Counter(r["task"] for r in mix_parts["val"])),
        "test_by_task": dict(Counter(r["task"] for r in mix_parts["test"])),
        "available_train": {n: len(records[n]["train"]) for n in records},
    }
    print(f"[mix] train_by_task = {report['mix']['train_by_task']}")

    # ---- 总览 ----
    total = {n: sum(len(v) for v in records[n].values()) for n in records}
    report["totals"] = total
    report["grand_total"] = sum(total.values())
    (META_DIR / "sft_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 三类合计 {report['grand_total']} 条；报告 → {META_DIR / 'sft_report.json'}")
    return 0


def verify(records, report) -> int:
    """核验产物：文件存在、行数一致、格式合规、train/val/test 无 id 重叠、无 <image> 缺失。"""
    ok = True
    problems = []
    seen_ids: dict[str, set] = defaultdict(set)
    gseen: dict[str, set] = {s: set() for s in ("train", "val", "test")}
    for name in ("triage", "consult", "vision", "mix"):
        for split in ("train", "val", "test"):
            p = SFT_DIR / name / f"{split}.jsonl"
            if not p.exists():
                problems.append(f"缺文件 {p}")
                ok = False
                continue
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            bad = 0
            for r in rows:
                if not isinstance(r.get("messages"), list) or len(r["messages"]) < 2:
                    bad += 1
                    continue
                roles = [m.get("role") for m in r["messages"]]
                if roles[0] != "system" or roles[-1] != "assistant" or "user" not in roles:
                    bad += 1
                    continue
                if "<image>" in json.dumps(r["messages"], ensure_ascii=False) and not r.get("images"):
                    bad += 1
                if r.get("images"):
                    for ip in r["images"]:
                        if not (FT_ROOT / ip).exists():
                            bad += 1
                if name != "mix":
                    seen_ids[f"{name}:{split}"].add(r["id"])
            # 组级（患者/病灶）收集：仅 vision 有分组键
            if name == "vision":
                for r in rows:
                    if r.get("group_id"):
                        gseen[split].add(f"{r.get('group_kind')}:{r['group_id']}")
            print(f"  [{name}/{split}] rows={len(rows)} 格式异常={bad}")
            if bad:
                problems.append(f"{name}/{split} 格式异常 {bad} 条")
                ok = False
    for name in ("triage", "consult", "vision"):
        tr, va, te = (seen_ids[f"{name}:{s}"] for s in ("train", "val", "test"))
        if tr & va or tr & te or va & te:
            problems.append(f"{name} 划分间存在 id 重叠")
            ok = False
    # ---- 阶段0 Gate G1：组级（患者/病灶）跨划分重叠必须为 0 ----
    leaks = {f"{a}∩{b}": sorted(gseen[a] & gseen[b])
             for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    leaked = sum(len(v) for v in leaks.values())
    print(f"  [group-leak] vision 组跨划分重叠 = "
          f"{ {k: len(v) for k, v in leaks.items()} }（train/val/test 组数 "
          f"{len(gseen['train'])}/{len(gseen['val'])}/{len(gseen['test'])}）")
    if leaked:
        problems.append(f"vision 存在 {leaked} 个组跨划分，样例 "
                        f"{[g for v in leaks.values() for g in v][:3]}")
        ok = False
    if ok:
        print("VERIFY OK：全部产物格式合规、划分无重叠、图像路径均存在 ✅")
    else:
        print("VERIFY FAIL：")
        for x in problems:
            print("  -", x)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
