# -*- coding: utf-8 -*-
"""专病名 → 四专科 确定性映射表（方案 A）。

背景
----
`data/text/label_3*.decon.csv` 的标签列 `labels_3_word` 是**专病名**（胃肠疾病 / 妇科炎症 / 湿疹 …），
`label_1*.decon.csv` 的标签列 `labels_1_word` 是**一级大科**（内科 / 皮肤性病科 / 五官科 …）。
项目的 `agent_config.normalize_specialty_keys()` 只覆盖大科名，专病名无一命中，
导致 `label_3_train`（164,054 行）与 `label_3_verylite_train`（20,277 行）的 `positive` 全为 0。
本模块补上「专病名 → 四专科」这一层的确定性查表。

口径来源
--------
分类依据是项目 `backend/app/config/agent_config.py` 中四专科的 `domain` 与 `capabilities` 字面定义：

- 皮肤科      domain = 皮肤及附属器疾病
- 骨科        domain = 骨骼、关节、肌肉与运动系统疾病
- 耳鼻喉科    domain = 耳、鼻、咽喉疾病
- 眼科        domain = 眼部疾病与视功能异常

三条补充口径（人工裁决，写在此处以便复核）：

1. **性传播疾病归皮肤科**：梅毒 / 尖锐湿疣 / 生殖器疱疹 / 非淋性尿道炎 / 艾滋病
   → 依据是国内「皮肤性病科」建制，且上游 `label_1_train` 的「皮肤性病科」标签
   已被 `normalize_specialty_keys()` 映射到 `dermatology`，两条口径保持一致。
2. **风湿免疫 / 代谢类不纳入**：类风湿 / 风湿 / 痛风 / 强直性脊柱炎 / 红斑狼疮
   → 其规范归属科室（风湿免疫科、内分泌科）不在本项目四专科内，
   强行归入骨科或皮肤科会把非本专科主诉写成该专科正样本，属于标签污染。
   这些主诉保留在负样本池，用于训练「识别非四专科主诉 → 输出空数组」的能力。
3. **亚专业名按其上位专科归口**：脊髓脊柱外科 / 足踝外科 → 骨科；口腔科系全部不纳入。

未纳入本表的专病名一律记入 `NON_SPECIALTY_DISEASES`，构成负样本池；
单测 `tests/test_specialty_taxonomy.py` 断言「语料中实际出现的专病名 ⊆ 本表 ∪ 负样本表」，
新增语料若引入未登记专病名会直接测试失败，避免静默落入负样本。
"""
from __future__ import annotations

# ---------------------------------------------------------------- 专病名 → 专科（36 条）
#: 键 = `labels_3_word` 中的专病名原文（须与语料逐字一致）；值 = 四专科中文名
DISEASE_TO_SPECIALTY: dict[str, str] = {
    # ---- 皮肤科 20 条（皮肤及附属器 + 性传播疾病）----
    "带状疱疹": "皮肤科",
    "扁平疣": "皮肤科",
    "湿疹": "皮肤科",
    "灰指甲": "皮肤科",
    "牛皮癣": "皮肤科",
    "生殖器疱疹": "皮肤科",
    "甲沟炎": "皮肤科",
    "瘢痕疙瘩": "皮肤科",
    "白癜风": "皮肤科",
    "皮肤过敏": "皮肤科",
    "尖锐湿疣": "皮肤科",
    "梅毒": "皮肤科",
    "脂溢性皮炎": "皮肤科",
    "脱发": "皮肤科",
    "腋臭": "皮肤科",
    "艾滋病": "皮肤科",
    "荨麻疹": "皮肤科",
    "非淋性尿道炎": "皮肤科",
    "鱼鳞病": "皮肤科",
    "唇炎": "皮肤科",
    # ---- 骨科 6 条（骨 / 关节 / 脊柱 / 手足外科）----
    "拇外翻": "骨科",
    "股骨头坏死": "骨科",
    "脊髓脊柱外科": "骨科",
    "足踝外科": "骨科",
    "骨关节病": "骨科",
    "骨髓炎": "骨科",
    # ---- 耳鼻喉科 6 条（耳 / 鼻 / 咽喉）----
    "咽喉炎": "耳鼻喉科",
    "耳聋": "耳鼻喉科",
    "耳鸣": "耳鼻喉科",
    "鼻息肉": "耳鼻喉科",
    "鼻炎": "耳鼻喉科",
    "鼻窦炎": "耳鼻喉科",
    # ---- 眼科 4 条（眼部疾病与视功能异常）----
    "斜视": "眼科",
    "白内障": "眼科",
    "视网膜病": "眼科",
    "青光眼": "眼科",
}

# ---------------------------------------------------------------- 非四专科（86 条）
#: 规范归属科室不在本项目四专科内 → 该主诉作负样本（`specialties: []`）
NON_SPECIALTY_DISEASES: frozenset[str] = frozenset({
    # 妇科 / 产科
    "妇科炎症", "妇科内分泌", "多囊卵巢综合症", "子宫肌瘤", "宫外孕", "宫颈癌",
    "宫颈糜烂", "月经不调", "附件炎", "更年期综合征", "妊高征",
    # 心血管 / 心外
    "冠心病", "心律失常", "心肌病", "心血管疾病", "高血压", "心外科",
    # 神经内 / 外科
    "三叉神经痛", "帕金森病", "癫痫", "神经衰弱", "神经心理专科", "脑出血",
    "脑梗塞", "脑瘫", "脑血管疾病", "面瘫", "重症肌无力",
    # 泌尿外科 / 肾内
    "前列腺疾病", "包皮包茎", "尿失禁", "尿路感染", "尿道下裂", "泌尿系结石",
    "肾结石", "肾功能衰竭", "肾炎", "性功能障碍",
    # 血液科
    "再障贫血", "白血病", "贫血", "血小板减少性紫癜", "骨髓增生异常综合症",
    # 呼吸 / 胸外
    "哮喘", "感冒", "肺癌", "胸外科", "食管癌",
    # 消化 / 普外 / 肝胆 / 肛肠
    "胃癌", "胃肠疾病", "胃肠外科", "直肠癌", "结肠癌", "肝癌", "肝胆外科",
    "肝胆疾病", "肛肠科",
    # 口腔科系
    "口腔外科", "口腔整形", "口腔粘膜病", "口臭", "唇腭裂", "牙周病", "龋齿",
    # 儿科系
    "小儿呼吸内科", "小儿消化内科", "小儿神经内科", "小儿神经康复科",
    "小儿血液科", "小儿心胸外科", "新生儿内科",
    # 风湿免疫 / 代谢 / 内分泌
    "类风湿", "风湿", "痛风", "强直性脊柱炎", "红斑狼疮", "甲状腺疾病", "糖尿病",
    # 其他外科 / 专科
    "乳腺外科", "头颈外科", "血管外科", "淋巴水肿", "烧伤烫伤", "外伤科",
    # 脏数据（上游语料噪声项，仅 1 行）
    "药物存放",
})

# ---------------------------------------------------------------- 派生索引与查询
CN_TO_KEY: dict[str, str] = {
    "皮肤科": "dermatology",
    "骨科": "orthopedics",
    "耳鼻喉科": "ent",
    "眼科": "ophthalmology",
}
KEY_TO_CN: dict[str, str] = {v: k for k, v in CN_TO_KEY.items()}

#: 四专科 key 的固定输出顺序（与 build_sft_dataset.norm_keys 保持一致）
KEY_ORDER: tuple[str, ...] = ("dermatology", "orthopedics", "ent", "ophthalmology")


def map_disease_keys(name: str) -> list[str]:
    """专病名 → 四专科 key 列表；未登记或非四专科返回空列表。"""
    cn = DISEASE_TO_SPECIALTY.get((name or "").strip())
    if not cn:
        return []
    key = CN_TO_KEY.get(cn)
    return [key] if key else []


def is_registered(name: str) -> bool:
    """该专病名是否已登记（映射表或负样本表任一）。"""
    t = (name or "").strip()
    return t in DISEASE_TO_SPECIALTY or t in NON_SPECIALTY_DISEASES


def all_registered() -> frozenset[str]:
    """已登记专病名全集，供覆盖率单测使用。"""
    return frozenset(DISEASE_TO_SPECIALTY) | NON_SPECIALTY_DISEASES


def coverage_summary() -> dict:
    """映射表自描述摘要，供报告与单测引用。"""
    from collections import Counter
    return {
        "mapped_total": len(DISEASE_TO_SPECIALTY),
        "negative_total": len(NON_SPECIALTY_DISEASES),
        "registered_total": len(all_registered()),
        "by_specialty": dict(Counter(DISEASE_TO_SPECIALTY.values()).most_common()),
    }


if __name__ == "__main__":                       # 便于人工速查
    import json
    print(json.dumps(coverage_summary(), ensure_ascii=False, indent=2))
