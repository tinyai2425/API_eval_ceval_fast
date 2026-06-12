"""新版 API 评估日志的精度评估入口（独立于 llm_eval）。

只做两件事：
  1) 精度评估——判断每个 CEval 用例的答案对错，按 project/flavor 汇总、按 vertical 细分；
  2) 语言质量分析——token 熵、重复率、是否给出答案，并出分布图。

不做任何性能评估（新版 API 返回格式也不含时延字段）。性能测试用例
（testCaseName 中 flavor 为 perf）会被单独剔除并另行报告，不污染 CEval 精度。

本工具不依赖 tokenizer / transformers：token 数取自响应 usage 字段，熵基于字符计算。

用法:
    python eval_accuracy.py <test_result_path> [--show_detail]
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Function"))

import parse_results
import summarize
import quality_plot


def parse_args():
    args = [a for a in sys.argv[1:] if a != "--show_detail"]
    if len(args) < 1:
        print("Usage: python eval_accuracy.py <test_result_path> [--show_detail]")
        sys.exit(1)
    test_result_path = args[0]
    show_detail = "--show_detail" in sys.argv
    return test_result_path, show_detail


def main():
    test_result_path, show_detail = parse_args()

    # 输出目录：与结果文件同级的 API/ 子目录
    out_dir = os.path.join(os.path.dirname(os.path.abspath(test_result_path)), "API")
    os.makedirs(out_dir, exist_ok=True)

    # 解析日志
    df = parse_results.parse_api_results(test_result_path)
    if df.empty:
        print("[WARN] 未解析到任何用例，请检查日志格式。")
        return

    # 拆分：性能用例 vs CEval 精度用例
    df_perf = df[df["is_perf"]].copy()
    df_ceval = df[~df["is_perf"]].copy()
    print(
        f"[SPLIT] total={len(df)}  ceval={len(df_ceval)}  "
        f"perf(excluded from accuracy)={len(df_perf)}"
    )

    # 精度 + 语言质量汇总（仅 CEval）
    save_summary_path = os.path.join(out_dir, "API_accuracy_summary.xlsx") if show_detail else None
    summarize.summarize_accuracy(df_ceval, verbal=show_detail, save_summary_path=save_summary_path)

    # 性能用例单独报告（不计入精度）
    summarize.report_perf_cases(df_perf)

    # 总体精度
    overall_acc = df_ceval["correct"].mean() * 100 if len(df_ceval) else float("nan")
    print(f"\n[Overall CEval Accuracy] {overall_acc:.2f}%  (n={len(df_ceval)})")

    # 语言质量分布图（仅 CEval）
    if show_detail and len(df_ceval):
        fig_path = os.path.join(out_dir, "analysis.png")
        quality_plot.analyze_entropy_and_repeat(df_ceval, save_fig_path=fig_path)


if __name__ == "__main__":
    main()
