#!/usr/bin/env bash
# Colab で走らせる、ザンルール（三人打ち）の対局AIの学習（docs/sanma_zan_ai_design.md。riichienv/zan_ai）。
# ノートブック colab/ai_colab_zan.ipynb が、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
# 四人打ちの学習（colab/job.sh、colab/ai_colab.ipynb）とは別のもの。
#
# 学習のフォルダは MJ_BASE/runs/zan1。切れて押し直したときは、続きから回る。記録は MJ_BASE/status/zan_zan1.log。
# 停止ボタン（Ctrl-C）で止めたときは、保存して止まる。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

NAME=zan1
python -m riichienv.zan_ai.train --run "$MJ_BASE/runs/$NAME" --updates 1000000 \
  2>&1 | tee -a "$MJ_BASE/status/zan_$NAME.log"
CODE="${PIPESTATUS[0]}"
echo "$NAME の終了コード：$CODE"
exit "$CODE"
