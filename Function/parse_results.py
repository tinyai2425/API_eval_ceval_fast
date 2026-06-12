"""解析新版 API 评估日志为 DataFrame。

新版日志每个测试用例由若干行组成：
  1) 请求行  (JSON)：{"model":..., "testCaseName":..., "messages":[{"role":"user","content":...}], "expect":"D", "options":{...}}
  2) 响应行  (JSON, OpenAI chat.completion 格式)：
       {"choices":[{"message":{"role":"assistant","content":...}, "finish_reason":...}], "usage":{...}}
  3) 时长行  (文本)：API_total_time: 18.71  ← 仅作记录，本精度评估不分析性能

与旧版（Ollama 风格 message.content + eval_duration）不同，新版用 choices[0].message.content，
且不含任何解码时延字段，因此天然无法做性能评估——这里只做精度与语言质量分析。

token 数量直接取自响应的 usage 字段（prompt_tokens / completion_tokens），无需 tokenizer；
若 usage 缺失则退化为字符数。
"""
import json
from typing import Dict, List, Union

import pandas as pd

from file_utils import iter_lines_safely
from verify_ans import verify_answer, parse_test_case_name, is_perf_case
from metrics import (
    get_answer,
    calculate_repetition_rate,
    calculate_char_entropy,
)


def _extract_response_content(resp: dict) -> str:
    """兼容 OpenAI 风格 (choices[0].message.content) 与旧 message.content。"""
    if "choices" in resp and resp["choices"]:
        return resp["choices"][0].get("message", {}).get("content", "")
    if "message" in resp:
        return resp["message"].get("content", "")
    return ""


def _is_request(obj: dict) -> bool:
    return isinstance(obj, dict) and "testCaseName" in obj and "messages" in obj


def _is_response(obj: dict) -> bool:
    return isinstance(obj, dict) and ("choices" in obj or "message" in obj)


def parse_api_results(input_path: str) -> pd.DataFrame:
    """解析日志为 DataFrame，逐用例计算精度与语言质量指标。

    采用状态机解析：遇到请求行开启新用例，随后的响应行补全内容，
    `API_total_time:` 行仅记录原始秒数（不参与分析）。对缺失时长行的情况也能容错。
    """
    results: List[Dict[str, Union[str, float, int, bool]]] = []
    current = None

    def flush(case):
        if case is None:
            return
        # 仅在拿到响应后才计算指标
        resp_text = case.get("response", "")
        case["get_ans"] = get_answer(resp_text)
        case["repeat"] = calculate_repetition_rate(resp_text)
        case["entropy"] = calculate_char_entropy(resp_text)
        # token 数优先取 usage，缺失则退化为字符数
        case["prompt_token_len"] = case.get("usage_prompt_tokens") or len(case.get("prompt", ""))
        case["response_token_len"] = case.get("usage_completion_tokens") or len(resp_text)
        case["correct"] = verify_answer(case.get("expect", ""), resp_text)
        results.append(case)

    for raw in iter_lines_safely(input_path):
        line = raw.strip()
        if not line:
            continue

        if line.startswith("API_total_time:"):
            if current is not None:
                try:
                    current["api_total_time"] = float(
                        line.replace("API_total_time:", "").strip()
                    )
                except ValueError:
                    current["api_total_time"] = None
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        if _is_request(obj):
            # 上一个用例收尾
            flush(current)
            current = {}
            case_name = obj.get("testCaseName", "")
            current["testCaseName"] = case_name
            project_name, flavor, vertical = parse_test_case_name(case_name)
            current["project_name"] = project_name
            current["flavor"] = flavor
            current["vertical"] = vertical
            current["is_perf"] = is_perf_case(flavor, vertical)

            messages = obj.get("messages", [])
            current["prompt"] = messages[0]["content"] if messages else ""
            current["expect"] = obj.get("expect", "")

            options = obj.get("options", {}) or {}
            current["temperature"] = options.get("temperature")
            current["top_k"] = options.get("top_k")
            current["top_p"] = options.get("top_p")
            current["repetitionPenalty"] = options.get("repeat_penalty")
            current["max_gen_tokens"] = options.get("num_predict")
            current["response"] = ""
        elif _is_response(obj):
            if current is not None:
                current["response"] = _extract_response_content(obj)
                usage = obj.get("usage", {}) or {}
                current["usage_prompt_tokens"] = usage.get("prompt_tokens")
                current["usage_completion_tokens"] = usage.get("completion_tokens")
        # 其它行忽略

    flush(current)

    df = pd.DataFrame(results)
    print(f"{len(df)} tests processed in results {input_path}")
    return df
