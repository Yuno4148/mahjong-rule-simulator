#!/usr/bin/env bash
# Colab で走らせる、ザンルール（三人打ち）の対局AIの試験（tests/test_zan_ai.py・tests/test_zan_colab.py）。
# 試験用のノートブック colab/ai_colab_zan_test.ipynb が、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を
# 渡して走らせる。学習のフォルダには触れない。画面の出力の記録は MJ_BASE/status/zan_test.log。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

python -m pip install -q pytest
python -m pytest tests/test_zan_ai.py tests/test_zan_colab.py -q 2>&1 | tee "$MJ_BASE/status/zan_test.log"
CODE="${PIPESTATUS[0]}"
echo "試験の終了コード：$CODE"
exit "$CODE"
