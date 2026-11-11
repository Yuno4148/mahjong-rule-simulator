# 実装担当への指示：迷いを残す項を全判断の平均にかける直しと、隠れている値の記録（対局AI）

## 目的
- 2本の比べの監査で、迷いを残す項（方策のエントロピーの項）を判断の種類ごとに平均してからかける今の作りでは、数の少ない判断（リーチ・カン・九種九牌）ほど1つあたりの重みが大きくなり、迷いが上限に張り付いていると分かった。
- 利用者の決定：案A（全判断の平均にかける）、重みは0.03。設計メモ（Claude Docs）版165。
- 監査の報告：docs/ai_handover/audits/2026-11-11_explore_compare.md（3章・4章・7章の「実装担当へ」）。

## 作業場所と決まり
- 作業場所：/home/user/mahjong-rule-simulator/.claude/worktrees/agent-ace7adc99abf9757d。新しい作業ツリーは作らない。
- 最初に `git fetch origin claude/ai-phase1-wip && git reset --hard FETCH_HEAD` で、作業用のブランチの最新（0569f73）にそろえる（未コミットの変更はない）。
- 本体は作り直さない。`uv sync`・`maturin develop` は打たない。コマンドは `uv run --extra ai --no-sync ...`。
- 学習は回さない。
- **行数の上限**：ソース（src/riichienv/ai）の増えは正味45行まで。テストの増えは正味30行まで。超えそうなら、止まって報告する。新しいファイルは作らない。
- 古いものは消して置き換える。ソースのコメントは今の姿だけを書く。
- コミット：`git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。push はしない。末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```

## 直すこと

1. **迷いを残す項を、全判断の平均にかける**（ppo.py `minibatch_loss`）
   - 損失の `ent_coef × kind_entropy` を、`ent_coef × 全判断のエントロピーの平均`（記録の `entropy` と同じ値）に替える。
   - 種類ごとの平均を損失のためだけに作っている所は消す。種類ごとの数（下の3）と、種類ごとのエントロピーの記録（report の E打牌〜E九種）は残す。
2. **既定値**（config.py）：`ent_coef` を 0.03 にする。
3. **log.jsonl に足す**（1回の更新ごと。`minibatch_loss` で数えている種類ごとの数は、捨てずに出す）
   - `n_discard`・`n_call`・`n_riichi`・`n_kan`・`n_kyushu`：その更新の1 epoch ぶんの判断の数
   - `do_rate_riichi`・`do_rate_kyushu`：集めたデータで、する（1）を選んだ割合
   - `call_rate`：鳴きの判断のうち、見送り以外を選んだ割合
   - `value_ev_final`：`1 − Var(結果 − value) ÷ Var(結果)`。結果は、その手番から局の終わりまでの報酬の合計（γ=1）。今の `value_ev` と同じ場所で計算する。
4. **評価の記録に足す**（evaluate.py。1局だけの評価の、最も高い手を選ぶ側）：学ぶ側の1局あたりのリーチ率と、1局あたりの鳴きの回数。eval.jsonl に書く。
5. **report の表に足す**（report.py。司令役はドライブで report.txt しか読めないので、表に出す）
   - 「学習中」の表：`打切`（10回のうち early_stop が真だった回数）、`方策歩`（steps の平均）、`価値歩`（value_steps の平均）、`価値EV終`（value_ev_final の平均）、`リーチ選`（do_rate_riichi）、`鳴き選`（call_rate）、`nリーチ`（n_riichi の平均）。
   - 「評価」の表：最も高い手の側の `リーチ` と `鳴き`。
   - ほかの値は log にだけ置く。
6. **colab/job.sh を、次の中身に置き換える**（司令役が書いたもの。そのまま置く）

```bash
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
```

7. **手順書（docs/ai_runbook.md）**：`ent_coef` の既定値と、迷いを残す項のかけ方を書いた所、report の表の列の説明（4.1）だけを直す。手順書は設計の文書なので、取り消し線と「（2026-11-11 改訂）」で直す。

## テスト
- 直すたびは、直した所のテストだけ。
- 最後に1回だけ、対局AIのテストを遅い印も含めて走らせる：`uv run --extra ai --no-sync pytest tests/test_ai_*.py -m "slow or not slow" --durations=5`。古い期待だけが落ちたときは、期待を新しい意味に合わせて直し、その1つだけ走らせ直す。それ以外の失敗は直さずに報告する。
- ruff の check と format を通す。

## 報告（短く、すべて終わってから1回だけ。待つ間にターンを終えない）
- コミットの番号
- 直したこと（1〜7を1行ずつ）
- 行数の前後（ソース・テスト）
- テストの件数と結果と時間
