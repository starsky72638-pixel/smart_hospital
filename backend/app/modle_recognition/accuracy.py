"""准确率（Accuracy）——模型识别能力评估指标之一。

准确率 = (TP + TN) / (TP + TN + FP + FN)

即：所有预测中，预测正确的比例（既包含正确识别的正例，也包含正确识别的负例）。

适用场景：类别分布均衡时有效。类别严重不平衡时（如罕见病），
高准确率可能具有误导性（模型只需把所有人都判成"没病"就能拿高分）。

注意：本模块只做计算，不编造数据。计算准确率需要真实的 TP/TN/FP/FN，
它们来自「人工标注的金标」与「模型预测」的对比（详见 ability_map.py 顶部说明）。
"""


def accuracy(tp: int, tn: int, fp: int, fn: int) -> float:
    """计算准确率。

    Args:
        tp: 真正例（True Positive），模型判为「正」且实际为「正」。
        tn: 真负例（True Negative），模型判为「负」且实际为「负」。
        fp: 假正例（False Positive），模型判为「正」但实际为「负」（误报）。
        fn: 假负例（False Negative），模型判为「负」但实际为「正」（漏报）。

    Returns:
        准确率，范围 [0.0, 1.0]。当总样本数为 0 时返回 0.0（避免除零）。
    """
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    return (tp + tn) / total
