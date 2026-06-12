"""语言质量相关指标：是否给出答案、重复率、字符熵。

本模块**不依赖 tokenizer / transformers**：
- token 数量直接取自 API 响应的 usage 字段（见 parse_results.py），无需分词；
- 熵改为基于字符计算（中文场景下「字 ≈ token」，足以反映输出坍缩 / 异常重复）。
"""
import re
import math
from difflib import SequenceMatcher
from collections import defaultdict

# 字符熵的“词表规模”基准常数。仅影响熵的绝对量级（不影响相对比较）；
# 取与常见中文模型词表相近的值，使 ent 阈值与历史口径大致可比。
CHAR_VOCAB_SIZE = 151936


def get_answer(answer: str) -> bool:
    """判断回答最后一个非空行是否包含“答案”二字（是否给出最终答案）。"""
    non_empty_splits = [s for s in answer.split("\n") if s.strip() != ""]
    if not non_empty_splits:
        return False
    return bool(re.search("答案", non_empty_splits[-1]))


def split_sentences(text: str) -> list:
    sentence_delimiters = r"[。！？；;.!?\n\r]+"
    return [
        s.strip()
        for s in re.split(sentence_delimiters, text)
        if s.strip() and len(s.strip()) >= 1
    ]


def calculate_repetition_rate(text: str, similarity_threshold: float = 0.85) -> float:
    """基于句子相似度的重复率（重复字符占比）。无需 tokenizer。"""
    sentences = split_sentences(text)
    total_chars = sum(len(s) for s in sentences)
    if total_chars == 0:
        return 0.0

    groups = defaultdict(list)
    for sent in sentences:
        matched = False
        for key in groups:
            if SequenceMatcher(None, key, sent).ratio() >= similarity_threshold:
                groups[key].append(sent)
                matched = True
                break
        if not matched:
            groups[sent].append(sent)

    repeated_chars = sum(
        sum(len(sent) for sent in group[1:])
        for group in groups.values()
        if len(group) > 1
    )
    return repeated_chars / total_chars


def calculate_char_entropy(text: str) -> float:
    """逐字符的自适应熵均值，用于衡量输出的“信息坍缩 / 异常重复”。

    采用与历史 token 熵一致的加一平滑公式，仅把分词单位换成字符，
    因而无需 tokenizer。值偏低 → 重复/坍缩越严重。
    """
    chars = list(text)
    total = len(chars)
    if total == 0:
        return 0.0

    counts = defaultdict(int)
    entropy_sum = 0.0
    for i, ch in enumerate(chars):
        count = counts[ch]
        probability = (count + 1) / (i + CHAR_VOCAB_SIZE)
        entropy_sum += -math.log2(probability)
        counts[ch] += 1

    return entropy_sum / total
