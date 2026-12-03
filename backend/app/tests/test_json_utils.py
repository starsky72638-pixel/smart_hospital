"""结构化输出解析（第 73 节原则九「结构化输出」）。

这一层的测试值得写细，因为它的失败模式**不可见**：解析器多吃了或少吃了
几个字符，`json.loads` 依然会成功，只是字段悄悄变了位置，最后表现为
「模型偶尔答非所问」。下面每个用例都对应真实模型确实会吐出来的一种形态。
"""

from __future__ import annotations

import pytest

from app.models.json_utils import JsonParseError, extract_json


class TestBasicShapes:
    def test_bare_object(self):
        assert extract_json('{"level": 3}') == {"level": 3}

    def test_fenced_json(self):
        text = '```json\n{"level": 3, "signals": ["胸痛"]}\n```'
        assert extract_json(text) == {"level": 3, "signals": ["胸痛"]}

    def test_fence_without_language_tag(self):
        assert extract_json('```\n{"a": 1}\n```') == {"a": 1}

    def test_prose_before_and_after(self):
        """真实模型最常见的形态：解释 + JSON + 客套话。"""
        text = (
            "好的，以下是分析结果：\n"
            '{"level": 3, "signals": ["呼吸困难"]}\n'
            "希望这些信息对您有帮助！"
        )
        assert extract_json(text) == {"level": 3, "signals": ["呼吸困难"]}

    def test_prose_with_trailing_brace_in_text(self):
        """正文里出现 `}` 不能干扰括号配平。"""
        text = '分析结果如下 {注意这不是 JSON}：\n{"level": 1}\n（完）'
        assert extract_json(text) == {"level": 1}

    def test_array_at_top_level(self):
        assert extract_json("[1, 2, 3]") == [1, 2, 3]

    def test_nested_object(self):
        payload = {"risk": {"level": 4, "signals": ["意识模糊"]}, "ok": True}
        assert extract_json('{"risk": {"level": 4, "signals": ["意识模糊"]}, "ok": true}') == payload

    def test_leading_whitespace_and_newlines(self):
        assert extract_json('\n\n  \t {"a": 1}  \n') == {"a": 1}


class TestStringHandling:
    """正则做不到的部分——括号与转义出现在字符串内部。"""

    def test_braces_inside_string_value(self):
        assert extract_json('{"note": "他说：{你好}"}') == {"note": "他说：{你好}"}

    def test_escaped_quotes_inside_string(self):
        assert extract_json(r'{"note": "他\"很\"疼"}') == {"note": '他"很"疼'}

    def test_escaped_backslash_before_quote(self):
        """`\\"` 是转义反斜杠 + 结束引号，不是转义引号。

        这条最容易写错：把 `\\` 当成普通字符会让括号配平提前终止，
        于是 JSON 被截断，报的却是「找不到合法 JSON」。
        """
        assert extract_json(r'{"path": "C:\\tmp", "n": 1}') == {"path": "C:\\tmp", "n": 1}

    def test_unbalanced_brace_inside_string(self):
        text = '{"text": "if (x) {", "ok": true}'
        assert extract_json(text) == {"text": "if (x) {", "ok": True}

    def test_chinese_and_emoji_survive(self):
        assert extract_json('{"note": "眼睛红😷"}') == {"note": "眼睛红😷"}


class TestFailures:
    """解析不出来时必须**抛异常**，而不是返回 None 或空字典。

    返回空字典是最坏的选择：调用方看到 `{"level": 0}` 这样的默认值，
    会把「没解析出来」当成「模型判断风险为 0」——一个安全方向上的错误。
    """

    def test_plain_text_raises(self):
        with pytest.raises(JsonParseError):
            extract_json("我不确定该怎么回答这个问题。")

    def test_empty_string_raises(self):
        with pytest.raises(JsonParseError):
            extract_json("")

    def test_none_raises(self):
        with pytest.raises(JsonParseError):
            extract_json(None)  # type: ignore[arg-type]

    def test_truncated_json_raises(self):
        """被 max_tokens 截断的输出——必须失败，让网关重试。"""
        with pytest.raises(JsonParseError):
            extract_json('{"level": 3, "signals": ["胸')

    def test_malformed_json_raises(self):
        with pytest.raises(JsonParseError):
            extract_json('{"level": 3,}')

    def test_jsonparseerror_is_valueerror(self):
        """它继承 ValueError，是为了让不关心细节的调用方也能统一捕获。"""
        assert issubclass(JsonParseError, ValueError)
