#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：本番のモデル（再設計）の、短い試し回し（trial2）。量を絞って、各段の時間と、GPU・メモリの負荷を測る。
#   1. 最初の牌譜（entall_e03 で東風戦 40・半荘戦 40）→ 局の分析モデル → 読みのモデル。
#   2. 更新を2回（1回32卓、同時に32卓。CPU と GPU を重ねない）。
#   3. 同じ学習の続きで、更新を2回（1回128卓、同時に128卓。重ねる）。途中で、読みのモデルの作り直しと評価が1回ずつ入る。
#   結果は MJ_BASE/runs/trial2/cycle_log.jsonl（1行ずつ）と、MJ_BASE/status/cycle_trial2.log。
# 切れて押し直したときは、続きから回る。停止ボタン（Ctrl-C）で止めたときは、このスクリプトも止まる。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

cycle() {  # cycle <フォルダの名前> <更新の回数（合計）> [設定 --名前 値 ...]
  local NAME="$1" UPDATES="$2"
  shift 2
  # 読みのデータ（数GB）は、ドライブではなく Colab の手元のディスクに置く（切れたら、次の作り直しで作り直す）
  export MJ_READS_DIR="/content/reads_$NAME"
  python -m riichienv.ai.cycle --run "$MJ_BASE/runs/$NAME" --updates "$UPDATES" \
    --stage1 "$MJ_BASE/runs/entall_e03/checkpoint.pt" --take-over "$@" 2>&1 | tee -a "$MJ_BASE/status/cycle_$NAME.log"
  echo "$NAME の終了コード：${PIPESTATUS[0]}"
}

TRIAL=(--boot-east 40 --boot-half 40 --learn-eval-every 3 --learn-eval-games 32 --cycle-rebuild-every 3
       --cycle-record-games 32 --reads-recent-games 80 --cycle-value-warmup-max 1)
# 前半：重ねない（PPO の間に次の対局を打たない）。GPU で、対局と学習の確率の食い違い（kl0）が 0 に近いかを見る
cycle trial2 2 "${TRIAL[@]}" --learn-games 32 --n-envs 32 --learn-overlap false
# 後半：重ねる。卓を増やして、時間と GPU・メモリの負荷を見る
cycle trial2 4 "${TRIAL[@]}" --learn-games 128 --n-envs 128 --learn-overlap true

# 本番（試し回しの結果を見て、量を決めてから戻す）：
# cycle redesign1 300 --boot-east 1000 --boot-half 1000 --n-envs 64
