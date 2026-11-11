# 監査の報告：テストが毎回遅い件と、整理4段の結果（対局AI）

## 主題と前提

- 主題は2つ。(a) テストの進め方をどう変えるか。(b) 整理4段（コミット 72cd2a8）の結果に問題がないか。
- 私はコードを読んだだけ。テストも学習も走らせず、時間も測らず、何も書き換えていない。
- 秒数の見込みはすべて推測。192秒・4分23秒・44秒は司令役の文書の値をそのまま使った。
- 読んだもの：`tests/conftest.py`、`tests/test_ai_*.py` 8本、`train.py`、`runner.py`、`checkpoint.py`、`generations.py`、`docs/ai_runbook.md`、3段目と4段目の差分。
- `audits/2026-11-11_update_boundary.md` は作業ツリーに無く、読めていない。「必ず確かめる」とした点は司令役の文書のとおりとして扱った。

## 結論

1. 司令役の案3つは方向として正しい。ただし案1（関係するファイルだけ走らせる）だけでは足りない。重いテストと軽いテストが同じファイルに混ざっているので、遅いテストの印（案2）が主役になる。
2. 遅さの中心は、`train_mod.train()` を実際に回すテスト25本（更新の合計は約91回）。このうち本当に学習を回す必要があるのは3本、メモリの確かめを入れて4本（更新は約12〜14回）。残りは学習を回さずに同じことを確かめられる。
3. 消えた確かめは戻すべき。残っているテストの `runner.pump()` 1行を、区切って回すループに変えれば戻る。対局は増えない。
4. 整理の結果に、動きを壊す問題は見つからなかった。直すべき点は手順書に2つある（RUN のファイルの一覧が無い、取り消し線が8行残っている）。
5. 作業場所は1つに決めて使い続ける。整理4段の間、Rust 側は1行も変わっていないので、本体の作り直しは1回も要らなかった。

---

## 1. テストの進め方

誰が何をして遅くなっているか（読んで確かめた）：
- 実装担当が、直すたびに `tests/test_ai_*` の124件を全部走らせている。
- `pyproject.toml` の `[tool.pytest]` に、遅いテストの印も、既定で外す設定も無い。`uv run pytest` と打てば必ず全部走る。
- 重いテストはファイルをまたいで散っている。たとえば `test_ai_stability.py`（788行）には、一瞬で終わる部品のテストと、更新7回の学習が同居している。「関係するファイルだけ」にしても、そのファイルが重い。

勧める形：

| いつ | 何を走らせるか | 目安 |
| --- | --- | --- |
| 直すたび | 直した所のテスト（`pytest tests/test_ai_xxx.py -k 名前`）。迷えば対局AIの速い組の全部（`pytest tests/test_ai_*.py`。遅い印は既定で外れる） | 対局AIの速い組の全部で30秒以内、1ファイル10秒以内 |
| コミットの前 | 対局AIの速い組の全部と ruff | 同上 |
| 節目（push の前、整理の1段の終わり）に1回だけ | リポジトリ全体を、遅い印も含めて（`pytest -m "slow or not slow" --durations=20`） | 数分。1日に数回まで |

- `--durations=20` を節目の1回に付ける。どうせ走らせる回で遅い順の表が取れるので、測るための追加の回が要らない。
- 対局AIの Python だけを直したときは、ほかの約600件（ルール、点数計算など）は直すたびには走らせない。対局AIのコードはそれらに影響しない。
- 1本の上限の目安：速い組では1本2秒まで。超えるものは、遅い印を付けるか、部品を直接呼ぶ形に直す。

実装担当に渡す形：
- `pyproject.toml` の `[tool.pytest]` に、`markers = ["slow: 学習をまるごと回すなど、時間がかかるテスト"]` と `addopts = ["-m", "not slow"]` を足す。
- 下の2章で「遅い印」としたテストに `@pytest.mark.slow` を付ける。
- 手順（README か実装担当への指示）に、上の表の3行を書く。
- 既定で外すと「節目に走らせ忘れる」危険がある。節目のコマンドを指示に明記し、司令役が push の前に結果を確かめる。

推測（確かめていない）：
- `-m` を後から指定すれば `addopts` の `-m` を上書きできるはず。実装担当が1回確かめる。
- pytest-xdist で並列に走らせれば節目の回がさらに縮む見込みだが、依存が増える。まず上の形だけで足りるかを見てからでよい。

## 2. 重いテストの見分けと減らし方

学習をまるごと回しているテスト（読んで数えた。更新の回数は `max_updates` の合計）：

| ファイル | テスト | train の回数／更新の合計 | 判断 |
| --- | --- | --- | --- |
| boundary | `test_stop_discards_parked_games_and_logs_them` | 1／3（東風戦） | 必要(C)にまとめる |
| boundary | `test_resume_gives_the_same_weights_as_running_straight`（2通り） | 6／16 | 必要(B)。4回に減らす |
| selfplay | `test_weights_used_in_an_update_stay_inside_...` | 1／6 | 回さずにできる |
| selfplay | `test_resume_drops_generations_newer_than_the_saved_update` | 3／5 | 回さずにできる |
| selfplay | `test_training_records_the_watch_values` | 1／4（東風戦） | 必要(C)にまとめる |
| selfplay | `test_outcome_command_picks_generations_from_the_run_folder` | 1／3 と outcome の main | 回さずにできる |
| stability | `test_train_stops_on_non_finite_without_overwriting_checkpoint` | 1／3 | 回さずにできる |
| stability | `test_main_exit_codes` | 2／約2 | 回さずにできる |
| stability | `test_numbered_snapshots_are_pruned_and_resumable` | 1／7 | 回さずにできる |
| stability | `test_sigint_saves_and_second_signal_exits_at_once` | 3／4（44秒かかったもの） | 回さずにできる |
| stability | `test_resume_drops_log_and_eval_rows_after_saved_update` | 2／3 と評価3回 | 回さずにできる |
| stability | `test_mixed_training_does_not_accumulate_ended_games_or_turns` | 1／6（判断500、半荘戦入り。おそらく最も重い） | 必要(D)。遅い印 |
| stability | `test_memory_usage_keys_and_limit` | 1／1 | 回さずにできる |
| stability | `test_log_and_eval_records_have_the_new_fields` | 1／2 と評価 | 必要(A)にまとめる |
| stability | `test_rollout_copy_is_used_and_synced_when_places_differ` | 1／2 | 必要(A)にまとめるか、更新1回に |
| stability | `test_report_table_and_warnings` | 1／2 と評価2回 | 必要(A)の記録を使う |
| display | `test_training_prints_short_lines_and_tables_and_writes_report_txt` | 1／3 と評価3回 | 必要(A)にまとめる |
| display | `test_report_command_prints_the_same_tables` | 1／2 と評価2回 | 必要(A)の記録を使う |
| workplace | `test_resume_uses_this_terminals_workplace_settings_not_saved_ones` | 3／3 | 回さずにできる |
| workplace | `test_start_is_recorded_on_every_process_start_and_save_records_commit` | 2／2 | 回さずにできる |
| workplace | `test_save_calls_to_cpu_for_every_saved_file` | 1／2 | 回さずにできる |
| workplace | `test_train_stops_on_lock_and_take_over_and_removes_lock_at_end` | 4／約3 | 回さずにできる |
| workplace | `test_train_touches_lock_each_update_and_releases_on_errors` | 3／4 | 回さずにできる |
| workplace | `test_outcome_checks_the_lock_but_evaluate_and_report_do_not` | 1／1 と outcome、evaluate の main | 回さずにできる |
| workplace | `test_resume_warns_when_commit_differs_and_not_otherwise` | 3／3 | 回さずにできる |

- 合計は25本（引数の違いを数えると26件）、train の呼び出しは約45回、更新は約91回。
- 更新0回で終わる軽いものが別に3本ある（`test_game_mode_east_without_mix_is_refused_at_start`、`test_warning_for_too_many_envs`、`test_training_refuses_a_seed_that_reaches_the_other_ranges`）。このままでよい。

train() は呼ばないが対局を多く打つもの（遅い印の候補。どれが実際に遅いかは、節目の `--durations` で決める）：
- `test_check_device_runs_on_cpu_only_and_skips_gpu`：確かめを3つ回したあと、main でもう一度全部回す。速さの測定が1秒ずつ入る。
- `test_one_latest_three_machines_gives_the_same_result_as_before`：控えとの照合。1局だけ24局、東風戦4局、半荘戦2局。
- `test_one_policy_only_for_any_number_of_envs` と `test_per_game_results_do_not_depend_on_n_envs` の、同時128局の場合。
- `test_one_update_uses_one_policy_only`：7通り × pump 6回。
- `test_tokens_at_every_decision_of_a_game`：ルールの組ごとに2局。
- `test_goal_evaluation_small`：東風戦と半荘戦を4局ずつ。

学習を回さずに確かめる形は4つある。`Trainer` が `__init__`、`update_once`、`save_periodic`、`run` に分かれているので、ソースは変えずにできる。

1. **`max_updates=0` で回す**。`Trainer.__init__` と最後の保存だけが走り、対局は打たない。`checkpoint.pt`、start の行、印（lock）、コミットの警告はすべてここで出る。
   - 対象：workplace の `resume_uses_this_terminals_workplace`、`start_is_recorded`、`train_stops_on_lock_and_take_over`、`resume_warns_when_commit_differs`、`outcome_checks_the_lock` の準備。
   - 「更新が3回進んだ」の確かめは外す。続きが動くことは必要(B)が見る。
2. **`Trainer.update_once` を偽物に差し替える**。偽物は `state.updates += 1` をして、log.jsonl に1行書き、決まった記録を返すだけ。対局も PPO も無しで、`run()` の回し方（止める合図、メモリの上限、印の更新、保存の時期）を確かめられる。
   - 対象：`sigint_saves_and_second_signal`、`memory_usage_keys_and_limit`（偽の記録の `rss_gb` を大きくする）、`main_exit_codes`、`train_touches_lock_each_update`、`numbered_snapshots`（`save_periodic` は本物のまま）、`save_calls_to_cpu`。
   - `train_stops_on_non_finite`：`update_once` は本物のまま、`ppo_update` を1回目から `NonFiniteError` を投げる偽物にする。集めるのは1回ぶんで済む。「保存を上書きしない」は、先に `max_updates=0` で作った保存が変わらないことで見る。重みが動かないことは、`test_non_finite_loss_and_gradient_stop_without_moving_weights` が直接見ている。
3. **部品を直接呼ぶ**。
   - `resume_drops_log_and_eval_rows`：`truncate_jsonl` を直接呼ぶ。つなぎは、`max_updates=0` で作った保存に行を足して、`max_updates=0` で再開する。
   - `resume_drops_generations`：`save_checkpoint` に `TrainState(updates=2)` を渡して保存を作り、`save_generation` で世代1〜4を置く。`Trainer(cfg, run, resume=True, ...)` を作って `choose_generations()` を呼ぶだけ。pump しない。
   - `outcome_command_picks_generations`：同じ準備（保存と世代を直接置く）のあと、outcome の main だけを回す。
   - `weights_used_in_an_update_stay_inside`：「使う重みが最新とその回の世代だけ」は、`test_one_update_uses_one_policy_only` の gens の場合が Runner の段で見ている。学習側のつなぎ（`choose_generations` が Actor と席の決め方に渡す）は、上と同じ準備で `choose_generations()` を呼んで、`runner.actor` の世代と `ctx.gens` を見る。
4. **1回の学習の記録を使い回す**。必要(A)の学習を、モジュール単位の fixture で1回だけ回し、表示、記録の欄、report のテストはそのフォルダを読むだけにする。`report_table_and_warnings` の前半と `report_command_prints_the_same_tables` は、`docs/ai_handover/logs/` の古い記録（`test_report_tables_are_made_from_old_named_logs` が使っている）でも足りる。

本当に学習を回す必要があるもの（最小で3本、メモリを入れて4本。すべて遅い印）：

- **(A) 段階1の通し、1本**。更新2回、`eval_every=1`、評価は小さく、`gen_every=1`、`rollout` の写しあり。確かめること：
  - 記録の欄と評価の記録
  - 画面の短い行、比べる表、report.txt
  - 更新2で世代1が実際に座ること
  - 推論の写しが更新に追いつくこと
- **(B) 止めて再開しても同じ重み、1本**。`gen_every=1` だけにして、続けて2回と、1回＋再開1回を比べる（更新は計4回。今は16回）。更新2で世代1が混ざるので、世代ありの道も通る。世代なしは、(A) と部品のテストに任せる。
- **(C) 段階2（東風戦）の通し、1本**。更新2回。止めた対局が出ること、`parked_discarded` の行、見張りの値、`outcome_nmse` を見る。今の `stop_discards_parked` と `training_records_the_watch_values` をまとめる。
- **(D) メモリが溜まらないこと、1本**。今の `mixed_training_does_not_accumulate`。何回かの更新を本物で回さないと意味がない。節目だけでよい。
- これで更新は約12〜14回になる（今は約91回）。節目の回の時間が何割減るかは推測で、測らないと言えない。

## 3. 消えた確かめ

戻すべき。理由（読んで確かめた）：
- 残っている合計の確かめは `test_ai_selfplay.py` の `test_segment_reward_is_the_prediction_difference_seen_from_that_seat`。これは `runner.pump()` を1回、区切りなしで呼ぶ。対局を局の区切りで止めて（`_park`）次の pump で戻す道を、1度も通らない。
- `test_one_update_uses_one_policy_only` は区切りをまたぐが、合計は見ていない。
- つまり、「止めて戻した対局で、局の結果の合計が、実際の最終的なポイント − 最初の予測に合う」を見るテストが、今は1つも無い。段階2の学習は必ずこの道を通る。

最も軽い戻し方（学習は回さない。対局は増えない。約6行）：
- 上の残っているテストの `segments = runner.pump()` を、次に置き換える。

```python
segments, pumps = [], 0
while pumps == 0 or runner.parked or runner.index < 4:
    pumps += 1
    segments += runner.pump(learn_decisions=60)
    assert runner.slots == []  # 学習の pump の後、枠は空
    assert pumps < 200
assert pumps > 2  # 何回かの pump をまたいでいる
```

- 後ろの確かめ（局ごとの予測の差、学ぶ側の合計、席の入れ替わり）はそのまま使える。打つのは同じ4局（東風戦と半荘戦の2通り）で、区切って打つだけ。
- 推測：`pumps > 2` と `swapped > 0` は成り立つ見込み（東風戦は4局以上あり、60判断はすぐ届く）。走らせて確かめてはいない。成り立たなければ、`learn_decisions` を小さくする。
- 消えたテストは、pump ごとに使う世代も入れ替えていた。世代の入れ替えは `test_one_update_uses_one_policy_only` が見ているので、合計の確かめには足さなくてよい。

## 4. 整理の結果

確かめたこと（読んだ）：
- 行数は報告どおり。ソース4,397行（`src/riichienv/ai/*.py`）、テスト2,653行（`test_ai_*` 2,592 ＋ `conftest.py` 61）。
- ソースに、取り消し線と「改訂」の日付の印は残っていない（0件）。

指示との違いの判断：
- **入口の関数が3つになったこと**：問題ない。3つとも使う所が2か所以上あり、役目が重ならない。
  - `build_models`：check_device、outcome、`load_player` が使う。
  - `load_player`：evaluate、goal が使う。
  - `select_generations`：train、outcome が使う。
- **`train.py` の `_setup` を置き換えなかったこと**：正しい。`_setup` は乱数の種を決めてからモデルを作り、`restore` が重み、最適化、乱数をまとめて戻す。`build_models` を挟むと重みを2度読むことになり、得が無い。
- **細かい点（直さなくてよい）**：再開のとき、`main`（536行）と `_setup`（182行）が `checkpoint.pt` を1回ずつ、計2回読む。整理の前からの形。

手順書（`docs/ai_runbook.md`）が RUN の一覧と止まり方を持っているか：
- **止まり方：ほぼある**。3.1 に `--time-limit`。3.2 に再開のときの行の取り除き。3.3 に Ctrl-C と SIGTERM、2回目、止めた対局を捨てること、終了コード 0・2・3・4・130。5章に損失が有限でないとき。6章にメモリ（MPS と CUDA の比べ方）。
- **止まり方で無いもの：`--max-updates`**。手順書のどこにも無い（検索で0件）。
- **RUN のファイルの一覧：無い**。各ファイルは別々の章に名前が出るだけ（normalization.json は 2.1、snapshots は 3.3、report.txt は 4.1、generations は 4.2、lock.json は 9.3、outcome.pt は 7章）。1か所で見られる表が無い。
  - `train.py` の冒頭は「RUN の中のファイルと、止まり方は docs/ai_runbook.md」と指している。指した先に一覧が無い状態。
  - 設定の名前 `keep_snapshots` と `gens_recent` も、手順書に無い（数だけ書いてある）。
- **取り消し線**：手順書に8行残っている（5、263、265、270、284、321、357行など）。4段目の「今の姿だけにする」と合わない。昔の姿は git に残る。

直し方（実装担当に渡す形）：
- 手順書の3章の頭に「RUN の中のファイル」の表を足す。約10行で、`train.py` から消した一覧と同じ中身。
- 3.1 に `--max-updates` を1行足す。
- `train.py` の冒頭の行を「docs/ai_runbook.md の3章」に直す。
- 手順書の取り消し線8か所を消す。265行の表は、見出しを「log.jsonl の値の見方」に変えて残す。`!S` の行（357行）は消す。

テスト側：消えた確かめは3章のとおり戻す。それ以外に、3段目の差分（boundary と、selfplay の合計の部分）で、落ちて困る確かめは見つからなかった。ほかのファイルの消したテストは、1本ずつは照合していない。

## 5. 作業の場所と本体の作り直し

確かめたこと（読んだ）：
- 作業ツリーが `.claude/worktrees/` に13個ある。
- 本体（Rust）の出来上がりは、各ツリーの `src/riichienv/_riichienv.cpython-313-x86_64-linux-gnu.so`。`.venv` は `.pth` で `src` を指している。
- 整理の始め（7d949f6）から終わり（72cd2a8）まで、`riichienv-core`、`riichienv-python`、`Cargo.toml`、`Cargo.lock` に差分は無い。4段の間、本体の作り直しは1回も要らなかった。

勧める形：
1. **実装担当の作業場所を1つに決めて、使い続ける**（司令役の案3のとおり）。`.venv` と `target` を残す。
2. **本体を作り直すのは、Rust 側が変わったときだけ**。始める前に次を打ち、差分が無ければ `uv sync` も `maturin develop` も打たない。対局AIの作業は `src/riichienv/ai/` の Python だけなので、ほぼ毎回これに当たる。
   `git diff --quiet <前に作ったコミット> HEAD -- riichienv-core riichienv-python Cargo.toml Cargo.lock uv.lock pyproject.toml`
3. **どうしても別の作業ツリーが要るとき**（並べて作業する場合）：Rust が同じなら、元のツリーの `.so` を新しいツリーの `src/riichienv/` に写し、元の `.venv` の python を `PYTHONPATH=<新しいツリー>/src` で使う。
   - これは推測。配置からは動く見込みだが、試していない。最初の1回、`import riichienv` が新しいツリーの `src` を指すかを実装担当が確かめる。
4. 使い終わった作業ツリー（今13個）は、`target` と `.venv` ごと消す。

## 確かめたものと推測の分け

- **確かめた（読んだ）**：
  - テストごとの train の回数と `max_updates`
  - pump と `_park` の動き
  - 残っている合計のテストが区切りをまたがないこと
  - 行数
  - 入口の関数を使っている所
  - 手順書の記述の有無
  - Rust 側に差分が無いこと
  - pytest の設定に印が無いこと
- **推測**：
  - 遅さの大半が train() を回す25本にあること（更新の回数からの見立て。秒数は測っていない）
  - 直した後の秒数
  - `pumps > 2` と `swapped > 0` が成り立つこと
  - `.so` を写す方法が動くこと
  - `addopts` の `-m` を後から上書きできること
  - xdist の効き目
- **読めなかったもの**：`audits/2026-11-11_update_boundary.md`（作業ツリーに無い）と、実装担当の「消したテストの一覧」。
