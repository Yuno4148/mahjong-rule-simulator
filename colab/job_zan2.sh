#!/usr/bin/env bash
# Colab で走らせる、ザンルールの新しい学習（runs/zan2。設計書 4〜7章）。
# 1回の起動で反復を進め、途中で切れても終わった段・塊から自動で再開する。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

python -m riichienv.zan_ai.iterate \
  --run "$MJ_BASE/runs/zan2" \
  --iterations 1000 \
  --keep_data_iters 0 \
  2>&1 | tee -a "$MJ_BASE/status/zan_zan2.log"
CODE="${PIPESTATUS[0]}"
echo "学習の終了コード：$CODE"
exit "$CODE"
