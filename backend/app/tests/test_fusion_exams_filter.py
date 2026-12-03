"""P1-a：融合层 `suggested_exams` 的归属校验与跨科过滤。

被测对象是 `app.agents.main_agent.agent._filter_suggested_exams` 这个纯函数。
它解决「融合模型把建议检查当自由文本填」带来的两类故障：

  ① 标签泄漏 / 占位语照抄 —— 把提示词里的填写要求（如「六、建议检查方向」
     「各专科去重后的合集」「(未识别)」）当内容输出；
  ② 跨科扩张 —— 把本轮不可用、或根本未被调用的专科的检查混进合集。

过滤的判据只有一个：**代码层事实**。即「本轮 status=ok 的专科自己给出的
suggested_exams 并集」才是合法来源；模型额外塞进、匹配不到这个并集的条目，
就是跨科/幻觉，删除。这与 `unavailable_specialties` / `specialty_sections`
的过滤是同一套哲学（第 38、64 节），只是作用在 exams 这个此前裸透传的字段上。

三条硬规则（保守，宁可少删不误删）：
  · 占位语一律删，但保留「（Mock）」前缀（mock 离线验收路径依赖）。
  · 跨科过滤只在合法集合非空时生效。
  · 归一化匹配失败即保留（而不是失败即删）。
"""

from __future__ import annotations

from app.agents.main_agent.agent import _filter_suggested_exams


def _spec_result(key: str, exams: list[str], status: str = "ok") -> dict:
    return {"specialty": key, "specialty_name": key, "status": status, "suggested_exams": exams}


class TestPlaceholderRemoval:
    """占位语 / 模板文字必须被剔除，但合法检查项保留。"""

    def test_template_text_is_removed(self):
        exams = ["六、建议检查方向", "各专科去重后的合集", "裂隙灯检查"]
        results = {"ent_eye": _spec_result("ent_eye", ["裂隙灯检查"])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["裂隙灯检查"]

    def test_unrecognized_marker_is_removed(self):
        exams = ["（未识别）", "视力与眼压测量"]
        results = {"ent_eye": _spec_result("ent_eye", ["视力与眼压测量"])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["视力与眼压测量"]

    def test_empty_and_whitespace_are_removed(self):
        exams = ["", "   ", "眼底检查"]
        results = {"ent_eye": _spec_result("ent_eye", ["眼底检查"])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["眼底检查"]

    def test_mock_tag_is_preserved(self):
        """离线 Mock 模式下整条链路都是占位，Mock 前缀项不能删。"""
        exams = ["（Mock）建议检查方向", "（Mock）占位检查方向"]
        results: dict = {}
        assert _filter_suggested_exams(exams, results, []) == exams


class TestCrossSpecialtyFilter:
    """跨科扩张必须剔除，但「确证属于可用专科」的检查保留。"""

    def test_exam_from_unused_specialty_is_removed(self):
        """本轮只派了五官科，模型却混入皮肤科的检查 → 删。"""
        exams = ["裂隙灯检查", "皮肤镜检查"]
        results = {"ent_eye": _spec_result("ent_eye", ["裂隙灯检查"])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["裂隙灯检查"]

    def test_exam_from_failed_specialty_is_removed(self):
        """皮肤科本轮 status=unavailable，其检查不能进合集。"""
        exams = ["裂隙灯检查", "真菌镜检"]
        results = {
            "ent_eye": _spec_result("ent_eye", ["裂隙灯检查"]),
            "dermatology": _spec_result("dermatology", ["真菌镜检"], status="unavailable"),
        }
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["裂隙灯检查"]

    def test_legit_exam_normalization_matches(self):
        """「裂隙灯检查：」这类带标点后缀的合法项，归一化后应能匹配并保留。"""
        exams = ["裂隙灯检查：", "纯音测听"]
        results = {"ent_eye": _spec_result("ent_eye", ["裂隙灯检查", "纯音测听"])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == [
            "裂隙灯检查：",
            "纯音测听",
        ]

    def test_dedup_preserves_order(self):
        exams = ["裂隙灯检查", "裂隙灯检查", "纯音测听"]
        results = {"ent_eye": _spec_result("ent_eye", ["裂隙灯检查", "纯音测听"])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["裂隙灯检查", "纯音测听"]


class TestConservativeFallback:
    """合法集合为空时，不做归属过滤，只做占位清洗 —— 避免误删。"""

    def test_no_legit_exams_keeps_unknown_items(self):
        """可用专科都没给检查时，模型合理补充的检查不能因「匹配不到」而被删。"""
        exams = ["血糖监测", "血压测量"]
        results = {"ent_eye": _spec_result("ent_eye", [])}
        assert _filter_suggested_exams(exams, results, ["ent_eye"]) == ["血糖监测", "血压测量"]

    def test_empty_input_is_empty_output(self):
        assert _filter_suggested_exams([], {}, []) == []

    def test_placeholder_still_removed_when_no_legit(self):
        """即便合法集合为空，占位语依然要清（占位清洗与归属过滤是两件事）。"""
        exams = ["六、建议检查方向", "血糖监测"]
        results: dict = {}
        assert _filter_suggested_exams(exams, results, []) == ["血糖监测"]
