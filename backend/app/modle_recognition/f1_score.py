"""F1 分数（F1 Score）——精确率与召回率的调和平均。

F1 = 2 * Precision * Recall / (Precision + Recall)

精确率和召回率往往存在此消彼长的权衡（trade-off），F1 用「调和平均」
把两者综合成一个指标。调和平均会惩罚极端值——只有当精确率和召回率
都比较高时，F1 才会高。

适用场景：类别不平衡、或需要同时兼顾查准与查全时，F1 比准确率更可靠。

注意：本模块只做计算，不编造数据。Precision / Recall 来自真实标注的对比结果。
"""


def f1_score(precision: float, recall: float) -> float:
    """计算 F1 分数。

    Args:
        precision: 精确率，范围 [0.0, 1.0]（见 precision.py）。
        recall: 召回率，范围 [0.0, 1.0]（见 recall.py）。

    Returns:
        F1 分数，范围 [0.0, 1.0]。当 precision + recall == 0 时返回 0.0。
    """
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
