#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：迷いを残す項を全判断の平均にかける直しのあと、重み 0.03 で、最初から更新200回（約12万局）まで。
#   学習の相手は自分と同じモデル、段階1、同時に128局。
# 切れて押し直したときは、保存の続きから、残りの回数だけ回す（使用中の印は外して続ける）。
# 停止ボタン（Ctrl-C）で止めたときは、保存して、このスクリプトも止まる（次の学習へ進まない）。

trap 'exit 130' INT TERM
cd "$MJ_REPO"
NORM="$MJ_REPO/docs/ai_handover/logs/stage1_run1/normalization.json"

run() {  # run <フォルダの名前> <エントロピーの重み> <更新の回数>
  local RUN="$MJ_BASE/runs/$1" DONE=0
  if [ -f "$RUN/checkpoint.pt" ]; then
    DONE=$(python -c "import sys,torch;print(torch.load(sys.argv[1],weights_only=False)['state']['updates'])" "$RUN/checkpoint.pt")
  fi
  if [ "$DONE" -lt "$3" ]; then
    if [ "$DONE" -gt 0 ]; then
      python -m riichienv.ai.train --out "$RUN" --resume --take-over --n-envs 128 --ent-coef "$2" --max-updates $(($3 - DONE))
    else
      python -m riichienv.ai.train --out "$RUN" --normalization "$NORM" --n-envs 128 --ent-coef "$2" --max-updates "$3"
    fi
    echo "$1 の終了コード：$?"
  fi
  python -m riichienv.ai.report --run "$RUN" > "$MJ_BASE/status/report_$1.txt" 2>&1
}

run entall_e03 0.03 200
