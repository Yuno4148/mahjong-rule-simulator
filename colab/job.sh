#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：本番のモデル（再設計）の学習の循環（riichienv.ai.cycle。手順書の 7.2）。
#   最初に、第1段階のモデル entall_e03 で牌譜（東風戦 1000・半荘戦 1000）を作り、局の分析モデルと読みのモデルを作る。
#   そのあと、押し引き・行動・価値の網を、半荘戦で更新300回まで学ばせる（50回ごとに読みのモデルを作り直す）。
# 切れて押し直したときは、保存（learn.pt）の続きから回る（使用中の印は外して続ける）。
# 停止ボタン（Ctrl-C）で止めたときは、このスクリプトも止まる。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

cycle() {  # cycle <フォルダの名前> <更新の回数（合計）>
  # 読みのデータ（数GB）は、ドライブではなく Colab の手元のディスクに置く（切れたら、次の作り直しで作り直す）
  export MJ_READS_DIR="/content/reads_$1"
  python -m riichienv.ai.cycle --run "$MJ_BASE/runs/$1" --updates "$2" \
    --stage1 "$MJ_BASE/runs/entall_e03/checkpoint.pt" --boot-east 1000 --boot-half 1000 \
    --n-envs 64 --take-over 2>&1 | tee -a "$MJ_BASE/status/cycle_$1.log"
  echo "$1 の終了コード：${PIPESTATUS[0]}"
}

cycle redesign1 300
