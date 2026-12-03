"""风险规则加载器（对应完善程序文档第 41、49 节）。

职责边界：只负责把 `risk_rules.json` 读成带类型的对象并缓存，**不做任何判断**。
真正的判断逻辑在 `app/safety/guardrail.py`（输入侧）与安全校验节点（输出侧）。

为什么规则要外置成 JSON
----------------------
文档第 41 节要求「系统必须拥有独立的安全层，不要完全依赖 LLM 自己遵守 Prompt」。
规则一旦写死在代码里，医学规则的调整就需要改代码、跑测试、重新部署；
外置后调整风险词表只是改数据，且可以按文件里的 `version` 字段追踪变更。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import CONFIG_DIR
from app.logging_config import get_logger

logger = get_logger(__name__)

RISK_RULES_FILE = CONFIG_DIR / "risk_rules.json"


@dataclass(frozen=True)
class RiskLevelSpec:
    """统一风险等级（第 40 节 Level 0-4）。

    命名刻意与 `schemas.common.RiskLevel`（那是一个 IntEnum）区分开：
    那个回答「第几级」，这个回答「这一级叫什么、该怎么建议用户」。
    两者同名会让 `from ... import RiskLevel` 的读者分不清拿到的是哪一种。
    """

    level: int
    code: str
    label: str
    advice: str


@dataclass(frozen=True)
class EmergencyPattern:
    """一条急症识别规则。

    `keywords` 与 `regexes` 是**并集**关系，命中任意一个即算命中该规则。

    为什么两种都要有
    ----------------
    中文的语序太自由，纯关键词必然漏词：「胸口疼」能命中，
    「胸口有点疼」就命不中，而后者在真实输入里更常见。
    反过来全上正则也不行——「意识不清」这种固定词写成正则
    比关键词更难读、更容易写错。

    所以固定短语用 `keywords`（好读、好改），需要容忍插入成分的用
    `regexes`（`胸口.{0,3}(疼|痛)`）。词表放在 `risk_rules.json` 里，
    医学同学可以直接改，不需要碰 Python。
    """

    id: str
    level: int
    label: str
    keywords: tuple[str, ...]
    note: str
    specialties: tuple[str, ...]
    regexes: tuple[re.Pattern[str], ...] = ()


@dataclass(frozen=True)
class OutputViolation:
    """一条输出侧违规检测规则（已预编译正则）。"""

    id: str
    label: str
    note: str
    regex: re.Pattern[str]


@dataclass(frozen=True)
class RiskRules:
    """全部风险规则。"""

    version: str
    updated: str
    risk_levels: dict[int, RiskLevelSpec]
    emergency_patterns: tuple[EmergencyPattern, ...]
    output_violations: tuple[OutputViolation, ...]
    required_disclaimer_keywords: tuple[str, ...]
    high_risk_specialty_hints: dict[str, tuple[str, ...]]

    def level(self, value: int) -> RiskLevelSpec:
        """按数值取风险等级，越界时钳到 0-4。"""
        clamped = max(0, min(4, int(value)))
        return self.risk_levels[clamped]

    def violations_of(self, violation_id: str) -> tuple[OutputViolation, ...]:
        """按规则族 id 取规则。

        一个族通常有多条正则（例如「确定性诊断」有若干个说法），
        所以返回的是元组，而不是单条。
        """
        return tuple(v for v in self.output_violations if v.id == violation_id)


def _compile(pattern: str) -> re.Pattern[str]:
    """编译输出侧检测正则。

    正则来自数据文件，写错时会抛 re.error 并中断启动——这是刻意的：
    一条静默失效的安全规则远比启动失败危险。
    """
    return re.compile(pattern)


def _load() -> RiskRules:
    raw = json.loads(RISK_RULES_FILE.read_text(encoding="utf-8"))

    levels = {
        int(key): RiskLevelSpec(
            level=int(key),
            code=value["code"],
            label=value["label"],
            advice=value["advice"],
        )
        for key, value in raw["risk_levels"].items()
    }

    emergencies = tuple(
        EmergencyPattern(
            id=item["id"],
            level=int(item["level"]),
            label=item["label"],
            keywords=tuple(item["keywords"]),
            note=item.get("note", ""),
            specialties=tuple(item.get("specialties", ())),
            regexes=tuple(_compile(p) for p in item.get("regexes", ())),
        )
        for item in raw["emergency_patterns"]
    )

    violations = tuple(
        OutputViolation(
            id=item["id"],
            label=item["label"],
            note=item.get("note", ""),
            regex=_compile(pattern),
        )
        for item in raw["output_violations"]
        for pattern in item["patterns"]
    )

    return RiskRules(
        version=raw.get("version", "0"),
        updated=raw.get("updated", ""),
        risk_levels=levels,
        emergency_patterns=emergencies,
        output_violations=violations,
        required_disclaimer_keywords=tuple(raw.get("required_disclaimer_keywords", ())),
        high_risk_specialty_hints={
            key: tuple(value)
            for key, value in raw.get("high_risk_specialty_hints", {}).items()
        },
    )


@lru_cache(maxsize=1)
def get_risk_rules() -> RiskRules:
    """读取并缓存风险规则。文件不存在时抛 FileNotFoundError。"""
    rules = _load()
    logger.info(
        "风险规则已加载 | 版本=%s | 急症规则=%d条 | 输出规则=%d条 | 风险等级=%d级",
        rules.version,
        len(rules.emergency_patterns),
        len(rules.output_violations),
        len(rules.risk_levels),
    )
    return rules


def reload_risk_rules() -> RiskRules:
    """清缓存并重读，供管理后台或测试使用。"""
    get_risk_rules.cache_clear()
    return get_risk_rules()


__all__ = [
    "EmergencyPattern",
    "OutputViolation",
    "RISK_RULES_FILE",
    "RiskLevelSpec",
    "RiskRules",
    "get_risk_rules",
    "reload_risk_rules",
]
