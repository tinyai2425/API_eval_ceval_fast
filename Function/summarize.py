"""精度与语言质量的汇总输出（按 project/flavor 汇总，按 vertical 细分）。

不包含任何性能列（TTFT/TPS 等）。新版 API 格式也不提供性能数据。
"""
import pandas as pd


def _summary_rows(df: pd.DataFrame):
    rows = []
    for (project_name, flavor), g in df.groupby(["project_name", "flavor"], dropna=False):
        rows.append({
            "Project": project_name,
            "Flavor": flavor,
            "Test No.": len(g),
            "prompt len": round(g["prompt_token_len"].mean(), 2),
            "response len": round(g["response_token_len"].mean(), 2),
            "get_ans": round(g["get_ans"].mean(), 2),
            "rp>0.1": round((g["repeat"] > 0.1).mean(), 4),
            "rp@99%": round(g["repeat"].quantile(0.99), 5),
            "ent<14.5": round((g["entropy"] < 14.5).mean(), 4),
            "ent@1%": round(g["entropy"].quantile(0.01), 2),
            "ACC": round(g["correct"].mean() * 100, 2),
        })
    return pd.DataFrame(rows)


def _breakdown_rows(df: pd.DataFrame):
    rows = []
    for (project_name, flavor, vertical), g in df.groupby(
        ["project_name", "flavor", "vertical"], dropna=False
    ):
        rows.append({
            "Project": project_name,
            "Flavor": flavor,
            "Vertical": vertical,
            "样本数": len(g),
            "prompt len": round(g["prompt_token_len"].mean(), 2),
            "response len": round(g["response_token_len"].mean(), 2),
            "get_ans": round(g["get_ans"].mean(), 2),
            "ACC": round(g["correct"].mean() * 100, 2),
        })
    return pd.DataFrame(rows)


def summarize_accuracy(df_ceval: pd.DataFrame, verbal: bool = False, save_summary_path: str = None):
    """打印（并可选保存）CEval 精度与语言质量汇总。"""
    df_summary = _summary_rows(df_ceval)
    print("\n[Summary] CEval accuracy & language quality")
    print(df_summary.to_string(index=False))

    df_breakdown = None
    if verbal:
        df_breakdown = _breakdown_rows(df_ceval)
        print("\n[Breakdown] by vertical")
        print(df_breakdown.to_string(index=False))

    if save_summary_path:
        with pd.ExcelWriter(save_summary_path) as writer:
            df_summary.to_excel(writer, sheet_name="summary", index=False)
            print(f"[Excel] Summary saved to sheet: summary ({save_summary_path})")
            if df_breakdown is not None:
                df_breakdown.to_excel(writer, sheet_name="breakdown", index=False)
                print("[Excel] Breakdown saved to sheet: breakdown")

    return df_summary, df_breakdown


def report_perf_cases(df_perf: pd.DataFrame):
    """单独报告性能测试用例（不计入 CEval 精度）。它们的“答案”几乎必然判错。"""
    if df_perf.empty:
        return
    n = len(df_perf)
    n_correct = int(df_perf["correct"].sum())
    print(
        f"\n[Perf cases excluded from CEval accuracy] "
        f"{n} performance test case(s); "
        f"{n_correct} marked correct (expected ~0, these are not real accuracy)."
    )
    rows = []
    for (project_name, flavor, vertical), g in df_perf.groupby(
        ["project_name", "flavor", "vertical"], dropna=False
    ):
        rows.append({
            "Project": project_name,
            "Flavor": flavor,
            "Vertical": vertical,
            "样本数": len(g),
            "response len": round(g["response_token_len"].mean(), 2),
            "correct": int(g["correct"].sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))
