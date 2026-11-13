# 下調べ：規則の計算機を本体に足す前に（作る順番の区切り2の前提）

作成：司令役（調べたのは、読むだけの調査役）。2026-11-13。「確」は読んで確かめたこと、「推」は推測。パスは riichienv-core/src からの相対。

## いまの対局AI用の計算（ai/）

- 確：ai/ のどの関数も、観測（`&Observation`）と `AiContext { rule, game_mode }` だけを受け取る。対局の状態（GameState）は読まない。
- 確：ai/ は、wasm のビルドでもコンパイルされる。ai/ に足すコードでは、pyo3・flate2 と、`#[cfg(feature="python")]` の付いた関数を使えない。純粋な Rust で書く。wasm と UI は、ai/ を呼んでいない。
- tokens.rs：第1段階の入力（f32 の並び）。`future_dealers`（この後の局の親）、局・各者・候補のトークン。
- candidates.rs：候補（行動、その後の手牌と副露、手の状態）を並べる。`CandidateBase::new(&Observation,&AiContext)`。
- hand_state.rs：`compute_hand_state(hand, melds, ctx) -> HandState`。向聴数（一般手・七対子・国士）、受け入れ（34種を1枚ずつ足して向聴数が下がるかを見る）、テンパイ時の待ちごとの役の有無（ロンとツモ）、ドラの枚数。
- danger.rs：コンボ数。両面・嵌張・辺張・シャンポン・単騎。現物とフリテンになる牌は0、両面のもう一方がフリテンならその形だけ0。入口 `danger_combos(&Observation,&GameRule)` は自分の視点に固定だが、中の `unseen_counts(&[u8;34])` と `combo_counts(unseen, furiten)` は純粋な関数で、見えている牌とフリテンの牌を外で作って渡せば、視点を替えられる。
- zentsuppa.rs：全ツッパの機械。

## 使い回せるもの

- 向聴数（shanten.rs）：`calc_normal`・`calc_chitoi`・`calc_kokushi`（`pub(crate)`）。数値だけを返す。面子・ターツへの分解は返さない。色ごとの分け方とブロックの数え方は、新しく書く必要がある。
- 点数（hand_evaluator.rs）：`HandEvaluator::new(tiles_136, melds)` と `calc_with_rule(win_tile, dora_indicators, ura_indicators, conditions, rule) -> WinResult`。13枚の手にアガリ牌を足して評価する。裏ドラは空を渡せば含めない。一発・海底・嶺上・槍槓は `Conditions` の既定が偽。形はあるが役がないときは `is_win=false`・`has_win_shape=true`。支払いに本場は含み、供託は含まない。
- 支払いの表（score.rs）：`calculate_score_with_options(han, fu, is_oya, is_tsumo, honba, num_players, ScoreOptions) -> Score{total, pay_ron, pay_tsumo_oya, pay_tsumo_ko}`。すべての点数を並べる表や関数はない（飜と符を回して作る）。切り上げ満貫・数え役満・役満の倍数の上限は、ルール設定で変わる。
- 着順（ranking.rs）：`ranks`・`places`・`points`・`uma_table` は純粋な関数。

## 切り出しが要るもの

- 確：局の結果の精算（ロン・ツモ・流局・リーチ棒・本場・供託）は、すべて対局の状態を書き換える手続き（state/mod.rs）の中に埋まっている。点数だけを計算する独立した関数はない。
- 確：局の進め方 `_advance_round`（state/mod.rs 1615行〜）は、トビ → アガリやめ・テンパイやめ → 本場と親 → 終わりの判定（延長を含む）→ 次の局、の順に判定する。読む値は、4人の点数・親・場風・本場・供託・対局の長さと、ルールの `tobi`・`return_score`・`agari_yame`・`nishi_iri`・`leftover_deposit_to_top`。
- 推：切り出すなら、「4人の点数、場風、親、本場、供託、対局の長さ、ルール、連荘か、流局か、途中流局か」を受け取り、「次の局（場風・親・本場・供託）」か「対局の終わり（終了時の点数）」を返す関数にする。

## 観測の注意

- 確：捨て牌 `discards[4]` は、鳴かれても列から消えない。並びの位置が巡目になる。
- 確：`tsumogiri_flags[4]`（手出しかツモ切りか）という項目はあるが、4人打ちの観測では埋められておらず、空のままである。手出しかツモ切りかを使う計算（払い、相手の読みのモデルの入力）の前に、埋める必要がある。
- リーチの宣言牌は `riichi_sutehais`、鳴かれたかは `melds` の `from_who`・`called_tile` から戻せる。残りの牌山は `wall_remaining`（王牌を除く）。一発の権利は `ippatsu[4]`。

## Python への橋渡しとテスト

- 確：`RiichiEnv.ai_tokens(obs)` は辞書を返す。数値の並びは little-endian の float32 のバイト列で、Python の側で numpy に読む。行動は pyclass のリスト。型の宣言は src/riichienv/_riichienv.pyi。
- 確：Rust のテストは、各ファイルの中の `mod tests`、src/tests.rs、riichienv-core/tests/*.rs（対局の終わり方、流し満貫、途中流局など）。README の走らせ方は `PYO3_PYTHON=$PWD/.venv/bin/python cargo test --all-targets --all-features`。
