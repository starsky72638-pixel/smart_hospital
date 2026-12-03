"""单元测试（对应完善程序文档第 58 节测试体系）。

第 58 节把测试分成七层，本目录覆盖其中**不依赖外部服务**的部分：

    Unit Test          test_json_utils / test_prompt_manager / test_schemas
    Agent Test         test_specialist_agents
    MCP Test           test_mcp
    Graph Test         test_routing / test_graph
    Multimodal Test    test_multimodal
    Safety Test        test_guardrail
    End-to-End Test    scripts/smoke_test.py（需要真服务，不在 pytest 里）

为什么 End-to-End 不在这里
--------------------------
它要起一个真的 FastAPI 进程、连真的 MySQL。放进 `pytest` 会让「跑单测」
从「两秒内出结果」变成「要先起服务」，于是没人再跑它。
`backend/scripts/smoke_test.py` 单独承担这一层，用 `check_env.py` 提示入口。

第 59 节的「医疗场景测试集」与第 57 节的评估体系需要**真实模型**才能测出
有意义的东西（mock 模式下模型行为是写死的），因此本目录只覆盖其中的
**确定性部分**：规则层风险识别与专科路由，见 `test_guardrail.py`
和 `test_routing.py` 里的场景用例。模型行为评估见 `docs/TESTING.md`。
"""
