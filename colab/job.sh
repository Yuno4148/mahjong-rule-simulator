#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：試行錯誤を増やす直しの比べ。学習の相手は自分と同じモデル、段階1、同時に128局。
#   explore_e10：エントロピーの重み 0.1（既定）。最初から、更新70回（約5万局）まで。
#   explore_e03：エントロピーの重み 0.03。最初から、更新70回まで。
# 切れて押し直したときは、保存の続きから、残りの回数だけ回す（使用中の印は外して続ける）。

cd "$MJ_REPO"
NORM="$MJ_REPO/docs/ai_handover/logs/stage1_run1/normalization.json"
TOTAL=70

run() {  # run <フォルダの名前> <エントロピーの重み>
  local RUN="$MJ_BASE/runs/$1" DONE=0
  if [ -f "$RUN/checkpoint.pt" ]; then
    DONE=$(python -c "import sys,torch;print(torch.load(sys.argv[1],weights_only=False)['state']['updates'])" "$RUN/checkpoint.pt")
  fi
  if [ "$DONE" -lt "$TOTAL" ]; then
    if [ "$DONE" -gt 0 ]; then
      python -m riichienv.ai.train --out "$RUN" --resume --take-over --n-envs 128 --ent-coef "$2" --max-updates $((TOTAL - DONE))
    else
      python -m riichienv.ai.train --out "$RUN" --normalization "$NORM" --n-envs 128 --ent-coef "$2" --max-updates "$TOTAL"
    fi
    echo "$1 の終了コード：$?"
  fi
  python -m riichienv.ai.report --run "$RUN" > "$MJ_BASE/status/report_$1.txt" 2>&1
}

run explore_e10 0.1
run explore_e03 0.03
