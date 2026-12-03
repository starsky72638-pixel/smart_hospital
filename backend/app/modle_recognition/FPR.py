"""假阳性率（False Positive Rate, FPR）——模型识别能力评估指标之一。

FPR = FP / (FP + TN)

即：实际为「负」的样本中，被模型误判为「正」的比例（误报率）。
FPR 越低越好（理想为 0）。它与特异度（Specificity = TN / (TN + FP)）互补：
    Specificity = 1 - FPR

医疗场景下，FPR 高意味着"很多没病的人被当成有病"，会带来不必要的恐慌和检查。

注意：本模块只做计算，不编造数据。FP/TN 来自「人工标注的金标」与「模型预测」的对比。
"""


def fpr(fp: int, tn: int) -> float:
    """计算假阳性率。

    Args:
        fp: 假正例（False Positive），模型判为「正」但实际为「负」（误报）。
        tn: 真负例（True Negative），模型判为「负」且实际为「负」。

    Returns:
        假阳性率，范围 [0.0, 1.0]。当实际没有负例（FP+TN=0）时返回 0.0。
    """
    if fp + tn == 0:
        return 0.0
    return fp / (fp + tn)
