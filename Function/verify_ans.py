"""答案正确性判断与测试用例名解析。

判断逻辑与原 llm_eval 精度评估保持一致：在回答的最后一个非空行
（最多取末尾 20 个字符）中查找期望答案。
"""
import re

# 测试用例名形如：
#   project-1-CEval-test-ceval-exam-val-accountant-0      （精度用例）
#   project-28-perf-test-prefill-1024-output-50-8         （性能用例）
# 分组：project_name / flavor / vertical
TEST_CASE_NAME_PATTERN = re.compile(
    r"^(?P<project_name>[a-zA-Z0-9_]+(?:-[a-zA-Z0-9_]+)*-[0-9]+)"
    r"-(?P<flavor>[a-zA-Z0-9_]+)-test-"
    r"(?P<vertical>[a-zA-Z0-9_]+(?:-[a-zA-Z0-9_]+)*)-[0-9]+$"
)

# 性能测试用例的 flavor / vertical 特征。这些用例要求模型复述长字符串，
# 其“答案”几乎必然判错，故不应计入 CEval 精度。
PERF_FLAVORS = {"perf"}


def verify_answer(expect, answer) -> bool:
    """在回答末尾查找期望答案，返回是否正确。"""
    expect_re = re.escape(expect.strip())
    if not expect_re:
        return False
    non_empty_splits = [s for s in answer.split("\n") if s.strip() != ""]
    if not non_empty_splits:
        return False
    last_line = non_empty_splits[-1]
    if len(last_line) > 20:
        last_line = last_line[-20:]
    return bool(re.search(expect_re, last_line, re.IGNORECASE))


def parse_test_case_name(case_name: str):
    """解析测试用例名，返回 (project_name, flavor, vertical)；无法解析时返回 (None, None, None)。"""
    matched = TEST_CASE_NAME_PATTERN.match(case_name or "")
    if matched:
        return matched.group("project_name"), matched.group("flavor"), matched.group("vertical")
    return None, None, None


def is_perf_case(flavor, vertical) -> bool:
    """判断是否为性能测试用例（不计入精度）。"""
    if flavor and flavor.lower() in PERF_FLAVORS:
        return True
    if vertical and vertical.lower().startswith("prefill"):
        return True
    return False
