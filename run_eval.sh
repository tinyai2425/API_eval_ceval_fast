#!/bin/bash
# 运行新版 API 精度评估（无需 tokenizer）
#
# 配置区域 ↓↓↓
TEST_RESULT_PATH="../example.txt"   # 新版 API 评估日志路径
SHOW_DETAIL=true                    # true: 输出细分表/Excel/分布图

if [ "$SHOW_DETAIL" = true ]; then
    python eval_accuracy.py "$TEST_RESULT_PATH" --show_detail
else
    python eval_accuracy.py "$TEST_RESULT_PATH"
fi
