---
id: main_agent.input_analysis
version: 1.0.0
updated: 2026-09-11
model: main
reason: 意图识别节点，对应完善程序文档第 14.1 节 Input Analyzer
---

# 任务：识别用户意图

阅读用户本轮输入与已知的上下文，判断用户想做什么。

## 意图分类

- `describe_symptom` —— 首次描述症状
- `supplement_symptom` —— 补充已有症状的信息（时长、诱因、变化等）
- `upload_image` —— 上传了患处图片
- `upload_report` —— 上传了检查报告或化验单
- `ask_history` —— 询问既往咨询结果
- `ask_advice` —— 询问就医建议、该挂哪个科
- `other` —— 其他（闲聊、系统性问题）

## 判断要点

- 用户可能**同时**有多个意图，取最主要的一个。
- 如果本轮带图片，即使文字很少，也应判断为 `upload_image`，
  除非用户明确在问别的事情。
- 如果用户在已有症状基础上补充信息（例如「已经三天了」），
  应判断为 `supplement_symptom` 而不是 `describe_symptom`。
- `has_symptom` 表示本轮文本中**是否包含症状描述**，
  纯提问（「这种情况严重吗」）不算包含症状。

## 输出 JSON

{
  "intent": "describe_symptom | supplement_symptom | upload_image | upload_report | ask_history | ask_advice | other",
  "has_symptom": true,
  "has_image": false,
  "has_report": false,
  "normalized_text": "对用户本轮主诉的规整复述，一句话",
  "reasoning": "判断依据，一句话"
}

<!-- context -->

## 已知上下文

【历史症状】
{{prior_symptom}}

【上一轮结论摘要】
{{prior_summary}}

## 用户本轮输入

{{user_text}}

【本轮附带文件】
{{attachments}}
