# -*- coding: utf-8 -*-
"""五官科合并（2026-09-28）的回归闸门。

这些断言存在的唯一理由是：本次合并踩过的坑**必须不能再无声复发**。
每一条都对应一次实际发生的故障，不是假想的防御：

1. 目录被一并合并 → 耳痛主诉再也进不了五官科（实测，见
   `E:\\smart_hospital\\tools\\acceptance\\ab_catalog_shape.json`）。
2. 路由提示词多写了一段「关于五官科」说明 → 眼科主诉从 ['眼科'] 变成
   ['耳鼻喉科','眼科']（实测，见 `ab_prompt_v10_v11.json` 的 P2 组）。
3. `risk_rules.json` 里漏改两条 `specialties` → 仍写着 `ophthalmology` / `ent`，
   指向已经不存在的 Agent key（实测，本次已修）。
"""
from __future__ import annotations

import json
from pathlib import Path

from app.agents.registry import agent_keys, capabilities, get_agents
from app.config.agent_config import (
    ROUTING_CATALOG,
    ROUTING_LABEL_TO_KEY,
    SPECIALTIES,
    SPECIALTY_BY_TOOL,
    SPECIALTY_ROUTING_LABELS,
    normalize_specialty_keys,
    routing_catalog_for,
    spec_target,
    subtypes_for_labels,
)
from app.models.gateway import _schema_payload
from app.prompts.manager import get_prompt_manager
from app.rag.config import SPECIALTY_COLLECTION_GROUPS, collection_specialties
from app.schemas.agent_io import RoutingDecision
from app.schemas.common import SpecialtyKey

RISK_RULES = Path(__file__).resolve().parents[1] / "config" / "risk_rules.json"

MERGE_KEYS = ("dermatology", "orthopedics", "ent_eye")


def test_agent_registry_has_three_specialties() -> None:
    """Agent 名单收敛为三个；枚举与注册表同步。"""
    assert [s.key for s in SPECIALTIES] == list(MERGE_KEYS)
    assert set(SpecialtyKey) == {SpecialtyKey(k) for k in MERGE_KEYS}
    assert sorted(get_agents()) == sorted(MERGE_KEYS)
    assert sorted(agent_keys()) == sorted(MERGE_KEYS)
    assert len(capabilities()) == 3
    assert sorted(SPECIALTY_BY_TOOL) == [
        "analyze_dermatology", "analyze_ent_eye", "analyze_orthopedics",
    ]


def test_model_facing_label_space_stays_four() -> None:
    """模型面标签空间必须仍是四值——改了它等于要求重训。"""
    assert SPECIALTY_ROUTING_LABELS == ("眼科", "耳鼻喉科", "骨科", "皮肤科")
    assert set(ROUTING_LABEL_TO_KEY) == set(SPECIALTY_ROUTING_LABELS)
    assert set(ROUTING_LABEL_TO_KEY.values()) <= {s.key for s in SPECIALTIES}

    enum = _schema_payload(RoutingDecision)["properties"]["specialties"]["items"]["enum"]
    assert enum == ["眼科", "耳鼻喉科", "骨科", "皮肤科"], f"grammar 枚举被改：{enum}"


def test_grammar_excludes_framework_only_fields() -> None:
    """subtypes 由框架填写，不能进 grammar（模型不该被要求输出它）。"""
    payload = _schema_payload(RoutingDecision)
    assert "subtypes" not in payload["properties"]
    assert "subtypes" not in payload["required"]


def test_both_merged_labels_map_to_same_agent() -> None:
    """眼科与耳鼻喉科都归到 ent_eye；目录外 key 仍被丢弃。"""
    assert normalize_specialty_keys("眼科") == ["ent_eye"]
    assert normalize_specialty_keys("耳鼻喉科") == ["ent_eye"]
    assert normalize_specialty_keys("五官科") == ["ent_eye"]
    assert normalize_specialty_keys("otolaryngology") == ["ent_eye"]
    assert normalize_specialty_keys("neurology") == []


def test_subtypes_preserve_fine_grained_source() -> None:
    """合并不等于丢信息：eye / ent 要能被回溯。"""
    assert subtypes_for_labels(["眼科", "耳鼻喉科"]) == {"ent_eye": ["eye", "ent"]}
    assert subtypes_for_labels(["骨科"]) == {}


def test_routing_catalog_stays_four_entries() -> None:
    """★ 关键回归闸门：喂给路由模型的目录必须仍是四条细粒度科室。

    把目录一并合并成一条 `ent_eye` 会导致「耳朵疼耳鸣」被路由到骨科+皮肤科，
    五官科那一轮完全收不到该患者（实测，`ab_catalog_shape.json`）。
    """
    assert [e.key for e in ROUTING_CATALOG] == [
        "dermatology", "orthopedics", "ent", "ophthalmology",
    ]
    assert spec_target(ROUTING_CATALOG[2]) == "ent_eye"
    assert spec_target(ROUTING_CATALOG[3]) == "ent_eye"
    assert spec_target(ROUTING_CATALOG[0]) == "dermatology"


def test_routing_catalog_is_filtered_by_available_agents() -> None:
    """目录按「本轮允许派发的 Agent」过滤，仍保持声明顺序。"""
    assert [e.key for e in routing_catalog_for(["ent_eye"])] == ["ent", "ophthalmology"]
    assert [e.key for e in routing_catalog_for(["dermatology"])] == ["dermatology"]
    assert [e.key for e in routing_catalog_for([])] == []
    assert [e.key for e in routing_catalog_for(MERGE_KEYS)] == [
        "dermatology", "orthopedics", "ent", "ophthalmology",
    ]


def test_rag_group_expands_to_both_physical_collections() -> None:
    """RAG 只在检索侧合并：ent_eye 展开成两个**仍存在**的物理库。"""
    assert SPECIALTY_COLLECTION_GROUPS == {"ent_eye": ("ent", "ophthalmology")}
    assert collection_specialties("ent_eye") == ("ent", "ophthalmology")
    # 未登记的专科原样返回，不能把皮肤科/骨科也卷进来
    assert collection_specialties("dermatology") == ("dermatology",)
    assert collection_specialties("orthopedics") == ("orthopedics",)


def test_retired_prompts_are_not_loadable() -> None:
    """旧的两份专科 Prompt 必须退役（`_` 前缀被 list_prompts 跳过）。"""
    ids = {t.id for t in get_prompt_manager().list_prompts()}
    assert "specialist.ent_eye" in ids
    assert "specialist.ent" not in ids
    assert "specialist.ophthalmology" not in ids
    # 未合并的两个专科不受影响
    assert "specialist.dermatology" in ids
    assert "specialist.orthopedics" in ids


def test_risk_rules_have_no_stale_specialty_keys() -> None:
    """risk_rules.json 不得再出现合并前的 Agent key（本次漏改过两条）。"""
    rules = json.loads(RISK_RULES.read_text(encoding="utf-8"))
    stale: list[tuple[str, str]] = []
    for pattern in rules["emergency_patterns"]:
        for hint in pattern.get("specialties", []):
            if hint in ("ent", "ophthalmology"):
                stale.append((pattern["id"], hint))
    assert not stale, (
        "急诊规则的 specialties 里仍有合并前的 Agent key（应改为 ent_eye）："
        f"{stale}"
    )
