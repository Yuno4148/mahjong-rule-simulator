"""学習の進み具合の画面を、GitHub Pages に上げる。

学習とは別に、上げ役（`--watch`）をいつも動かしておく。上げ役は、学習のフォルダ（`WATCHED`）ごとに、記録
（`MARKS`）が書き変わるたびに、その学習の画面を上げる。学習の側は、上げることを知らない（新しい学習を足しても、
上げ役は `WATCHED` に1行足すだけで済み、学習を止めずに上げ方を直せる）。画面（HTML）と、数字のファイル
（data.json）だけを、画面用の公開リポジトリ（`PAGES_REPO`）に push する。AIのソースと網は、上げない。

公開の場所には、学習ごとに、学習のフォルダと同じ名前のフォルダ（`solo/`・`discard/`・`push/`）を作り、その学習の
画面と数字を置く。学習を上げても、ほかの学習のフォルダには触らない。どの画面にも、いちばん上に学習の切り替え
（switch.html）を足す。切り替えは、公開の場所にある学習の一覧（runs.json。上げるたびに書き直す）を読んで並べるので、
新しい学習の画面ができても、前に上げた画面を上げ直さずに済む。いちばん上（`PAGES_URL`）には、切り替えだけを置く。

| 学習 | 画面 | 数字 |
| --- | --- | --- |
| 一人麻雀（`solo`） | solo_report.html | solo_report.py の `data` |
| 打牌選択（`discard`）・押し引き（`push`） | learn_report.html | learn_numbers.py の `report_data` |

PCごとの設定は、要らない。このリポジトリを GitHub から取ってきて push できるPCなら、そのまま上げられる（同じ
GitHub の認証を使う）。上げるたびに、いまあるものを取ってきて、自分の学習のフォルダと一覧だけを入れ替え、1つの
コミットにして上書きする（履歴は残さない）。上げるのに失敗しても、上げ役は止まらない（知らせを1行出し、次の見回りで
また上げる）。

    python -m riichienv.ai.publish --watch                    # 上げ役（いつも動かしておく）
    python -m riichienv.ai.publish --run ~/mahjong-runs/discard   # 手で1回上げる（フォルダの名前で学習が決まる）
    python -m riichienv.ai.publish --run ~/mahjong-runs/solo --goal 3000  # goal は、学習の --rounds と同じ数
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

from . import runs

PAGES_REPO = "https://github.com/Yuno4148/mahjong-ai-progress.git"  # 画面と数字だけを置く、公開のリポジトリ
PAGES_URL = "https://yuno4148.github.io/mahjong-ai-progress/"
# 画面のファイルは、中身だけが書いてある。外側は、ここで足す
PAGE_HEAD = (
    '<!doctype html>\n<html lang="ja">\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'
    "<style>:root{padding:env(safe-area-inset-top,0px) 0 env(safe-area-inset-bottom,0px)}"
    "body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>\n"
)
# コミットの名前は、決まったものにする（公開のリポジトリに、PCの持ち主の名前とメールを出さない）
AUTHOR = ("-c", "user.name=mahjong-ai", "-c", "user.email=mahjong-ai@users.noreply.github.com")
# 上げ役が見る学習：フォルダ（runs.py）ごとの、画面の種類と、切り替えに出す名前（並びは切り替えの並び）
WATCHED = {runs.SOLO: ("solo", "一人麻雀"), runs.DISCARD: ("learn", "打牌選択"), runs.PUSH: ("learn", "押し引き")}
# 画面の種類ごとの、書き変わったら上げる記録のファイル
MARKS = {"solo": ("solo_log.jsonl",), "learn": ("learn_log.jsonl", "learn_eval.jsonl")}
LIST = "runs.json"  # 公開の場所にある学習の一覧（切り替えが読む）
SWITCH = "switch.html"  # 学習の切り替え。どの画面にも足す
GOAL = "goal.json"  # 一人麻雀の学習の、最後の巡（solo_learn.py の --rounds。始めるたびに書く）
WATCH_SECONDS = 60.0  # 上げ役の見回りの間隔


def moving(run: str, record: str, period: float) -> str:
    """学習 `run` が動いているか（記録のファイル `record` が、`period` 秒の2倍より長く書かれていなければ、
    止まっている）と、学習のログ（`run`.log）のエラーの件数。画面の「いま」の添え書き。"""
    log = run.rstrip("/") + ".log"
    errors = "—"
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            errors = str(sum(any(w in line for w in ("Traceback", "Error", "Killed", "止める")) for line in f))
    idle = time.time() - os.path.getmtime(os.path.join(run, record))
    text = "動いている" if idle < period * 2 + 120 else f"止まっている（{idle / 60:.0f}分 記録なし）"
    return f"{text}　エラー {errors}件"


def when(seconds: float) -> str:
    """いまから `seconds` 秒あとの時刻（画面の見込みの書き方）。"""
    return time.strftime("%m/%d %H:%M", time.localtime(time.time() + seconds)) + " ごろ"


def machine(learning: str) -> list[tuple[str, str, str]]:
    """画面の、PC がどれだけ使われているかの行：CPU と、メモリ（`learning` は、学習が使っている量の書き方）。"""
    free = ""
    try:
        text = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10, check=False).stdout
        free = "空き " + text.strip().splitlines()[-1].split(":")[-1].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return [("CPU", f"{os.getloadavg()[0]:.1f}", f"{os.cpu_count()}コア"), ("メモリ", free, f"学習 {learning}")]


def content(kind: str, run: str, goal: int) -> tuple[str, dict]:
    """学習の種類 `kind` の、画面のファイルの名前と、数字。"""
    if kind == "solo":
        from . import solo_report  # noqa: PLC0415  使う学習のものだけを読み込む

        return "solo_report.html", solo_report.data(run, goal)
    from . import learn_numbers  # noqa: PLC0415

    return "learn_report.html", learn_numbers.report_data(run)


def page(body: str, here: str, root: str) -> str:
    """画面のファイル：外側（`PAGE_HEAD`）と、中身 `body` と、学習の切り替え。`here` は見ている学習のフォルダの
    名前（いちばん上は空）、`root` は公開の場所のいちばん上への道（runs.json と、ほかの学習の場所の前に付ける）。"""
    here_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here_dir, SWITCH), encoding="utf-8") as f:
        switch = f.read().replace("{root}", root).replace("{here}", here)
    return PAGE_HEAD + body + switch


def publish(name: str, run: str, goal: int = 0, repo: str = PAGES_REPO) -> str:
    """学習 `name`（`WATCHED` のフォルダの名前）の、フォルダ `run` のいまの数字と画面を、`repo` の同じ名前のフォルダに
    上げる。いちばん上の切り替えと学習の一覧も書き直す。画面のURLを返す。"""
    file, data = content(WATCHED[name][0], run, goal)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), file), encoding="utf-8") as f:
        body = f.read()
    git = lambda cwd, *args: subprocess.run(  # noqa: E731
        ("git", *args), cwd=cwd, check=True, capture_output=True, timeout=120
    )
    with tempfile.TemporaryDirectory() as work:
        try:  # いまあるものを取ってくる（ほかの学習の画面を残すため）。まだ何もなければ、空から始める
            git(work, "clone", "-q", "--depth", "1", repo, ".")
        except subprocess.CalledProcessError:
            git(work, "init", "-q")
        # ほかの学習のフォルダだけを残す（自分のフォルダと、いちばん上のファイルは書き直す。前の作りの残りも消す）
        for entry in os.listdir(work):
            if entry != ".git" and (entry == name or entry not in WATCHED):
                path = os.path.join(work, entry)
                shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        os.makedirs(os.path.join(work, name))
        with open(os.path.join(work, name, "index.html"), "w", encoding="utf-8") as f:
            f.write(page(body, name, "../"))
        with open(os.path.join(work, name, "data.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        published = [[n, title] for n, (_, title) in WATCHED.items() if os.path.isdir(os.path.join(work, n))]
        with open(os.path.join(work, LIST), "w", encoding="utf-8") as f:
            json.dump(published, f, ensure_ascii=False)
        with open(os.path.join(work, "index.html"), "w", encoding="utf-8") as f:
            f.write(page("<title>学習の進み具合</title>\n<style>:root{color-scheme:light dark}</style>\n", "", ""))
        open(os.path.join(work, ".nojekyll"), "w").close()  # Pages に、ファイルをそのまま出させる
        for args in (
            ("checkout", "-q", "--orphan", "fresh"),
            ("add", "-A"),
            (*AUTHOR, "commit", "-q", "-m", "画面と数字"),
            ("push", "-q", "--force", repo, "HEAD:main"),
        ):
            git(work, *args)
    return PAGES_URL + name + "/"


def write_goal(run: str, rounds: int) -> None:
    """一人麻雀の学習の、最後の巡を残す（画面の「終わりの見込み」に使う）。"""
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, GOAL), "w") as f:
        json.dump({"rounds": rounds}, f)


def read_goal(run: str) -> int:
    try:
        with open(os.path.join(run, GOAL)) as f:
            return int(json.load(f)["rounds"])
    except (OSError, ValueError, KeyError):
        return 0


def watch_once(last: dict, root: str = runs.ROOT, send=None) -> dict:
    """見回り1回：学習ごとに、記録が前に上げたときから書き変わっていれば、その学習の画面を上げる。上げたときの記録の
    時刻を `last` に残して返す。"""
    send = send or (lambda name, run: publish(name, run, read_goal(run) if WATCHED[name][0] == "solo" else 0))
    for name, (kind, _) in WATCHED.items():
        run = os.path.join(root, name)
        stamps = [os.path.getmtime(p) for p in (os.path.join(run, m) for m in MARKS[kind]) if os.path.exists(p)]
        if not stamps or last.get(name) == max(stamps):
            continue
        try:
            send(name, run)
            last[name] = max(stamps)
        except Exception as e:  # noqa: BLE001  上げられなくても、上げ役は止めない
            print(f"{name} の画面を上げられなかった：{e}", flush=True)
    return last


def watch(period: float = WATCH_SECONDS) -> None:
    """上げ役：`period` 秒ごとに見回る（止めるまで動き続ける）。"""
    last: dict = {}
    while True:
        watch_once(last)
        time.sleep(period)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true", help="上げ役として、記録が書き変わるたびに上げ続ける")
    parser.add_argument("--run", help="手で1回上げる学習のフォルダ（フォルダの名前で学習が決まる）")
    parser.add_argument("--goal", type=int, default=0, help="一人麻雀の学習の、最後の巡（学習の --rounds と同じ数）")
    args = parser.parse_args(argv)
    if args.watch:
        watch()
    elif args.run:
        name = os.path.basename(os.path.normpath(args.run))
        if name not in WATCHED:
            parser.error(f"--run のフォルダの名前は {'・'.join(WATCHED)} のどれか")
        print(publish(name, args.run, args.goal or read_goal(args.run)))
    else:
        parser.error("--watch か --run")


if __name__ == "__main__":
    main()
