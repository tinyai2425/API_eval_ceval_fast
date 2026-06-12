# API_eval — 新版 API 精度评估（独立）

独立于 `llm_eval` 的精度评估工具，针对**新版 API 返回格式**（OpenAI `chat.completion` 风格）。
只做**精度评估**（答案对错）与**语言质量分析**（字符熵、重复率、是否给出答案），
**不做任何性能评估**——新版 API 格式不含时延字段，无法也无需分析性能。

**无需 tokenizer / transformers**：token 数量直接取自响应的 `usage` 字段，熵基于字符计算。

## 与旧版的格式差异
- 旧版响应：`{"message":{"content":...}, "eval_duration":...}`（Ollama 风格，含解码时延）
- 新版响应：`{"choices":[{"message":{"content":...}}], "usage":{...}}`（OpenAI 风格，无时延）

日志仍是每个用例 3 行：请求 JSON / 响应 JSON / `API_total_time: <秒>`。
`API_total_time` 仅作记录，不参与分析。

## 性能测试用例的处理
性能用例（`testCaseName` 中 flavor 为 `perf`，如
`project-28-perf-test-prefill-1024-output-50-8`）要求模型复述长字符串，其“答案”几乎必然判错。
本工具会**自动剔除**这些用例，使其**不计入 CEval 精度**，并在结尾**单独报告**。

## 安装（在新电脑 / 新环境从零开始）
```bash
# 建议使用全新虚拟环境
python -m venv venv && source venv/bin/activate     # 或 conda create -n api_eval python=3.10 && conda activate api_eval
pip install -r requirements.txt
```
依赖只有 `pandas / numpy / matplotlib / openpyxl / chardet`，不含 transformers、torch。

## 用法
```bash
python eval_accuracy.py <test_result_path> [--show_detail]
# 或编辑配置后：
bash run_eval.sh
```
- `test_result_path`：新版 API 日志（如 `../example.txt`）
- `--show_detail`：额外输出按 vertical 的细分表、Excel 汇总、熵/重复率分布图

输出（含 Excel 与图像）写入结果文件同级的 `API/` 子目录。

## 输出指标
- `ACC`：精度（答案正确率，%）
- `get_ans`：最后一行包含“答案”的比例
- `rp>0.1` / `rp@99%`：重复率分布
- `ent<14.5` / `ent@1%`：字符熵分布（偏低提示输出坍缩/异常重复）

## 结构
```
API_eval/
  eval_accuracy.py        # 入口
  run_eval.sh             # 运行脚本
  requirements.txt        # 依赖（无 tokenizer）
  Function/
    parse_results.py      # 解析新版日志 → DataFrame，逐用例算指标（token 取自 usage）
    verify_ans.py         # 答案对错判断 + 用例名解析 + perf 识别
    metrics.py            # 是否给出答案 / 重复率 / 字符熵（无 tokenizer）
    summarize.py          # 汇总表、细分表、perf 单独报告
    quality_plot.py       # 熵/重复率分布图
    file_utils.py         # 安全编码读取
```
