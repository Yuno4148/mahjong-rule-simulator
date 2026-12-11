"""画面の上げ役（publish.py の `--watch`）：学習ごとに、記録が書き変わるたびに、その学習の画面を上げる。学習の側は
上げない。公開の場所には、学習ごとのフォルダと、学習の切り替えを置く。"""

import json
import os
import subprocess

from riichienv.ai import publish, runs


def touch(path, stamp):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a"):
        pass
    os.utime(path, (stamp, stamp))


def test_watch_publishes_each_learning_only_when_its_record_changes(tmp_path):
    sent = []
    send = lambda name, run: sent.append((name, os.path.basename(run)))  # noqa: E731
    touch(tmp_path / runs.DISCARD / "learn_log.jsonl", 100)
    touch(tmp_path / runs.PUSH / "learn_log.jsonl", 300)
    last = publish.watch_once({}, str(tmp_path), send)
    # どちらが新しいかで1つを選ばず、学習ごとに上げる
    assert sorted(sent) == [(runs.DISCARD, runs.DISCARD), (runs.PUSH, runs.PUSH)]
    publish.watch_once(last, str(tmp_path), send)  # 書き変わっていなければ、上げない
    assert len(sent) == 2
    touch(tmp_path / runs.DISCARD / "learn_eval.jsonl", 400)  # 評価の記録も見る
    publish.watch_once(last, str(tmp_path), send)
    assert sent[-1] == (runs.DISCARD, runs.DISCARD) and len(sent) == 3


def test_a_failed_publish_does_not_stop_the_watch_and_is_tried_again(tmp_path):
    touch(tmp_path / runs.PUSH / "learn_log.jsonl", 100)

    def fail(name, run):
        raise RuntimeError("push できない")

    last = publish.watch_once({}, str(tmp_path), fail)
    assert runs.PUSH not in last
    sent = []
    publish.watch_once(last, str(tmp_path), lambda name, run: sent.append(name))
    assert sent == [runs.PUSH]


def test_each_learning_gets_its_own_folder_and_the_switch_lists_them(tmp_path, monkeypatch):
    """学習を上げても、ほかの学習のフォルダは残る。前の作りの残り（hanchan/ など）は消える。切り替えの一覧には、
    公開の場所にある学習が、`WATCHED` の並びで入る。"""
    repo = tmp_path / "pages.git"
    subprocess.run(["git", "init", "-q", "--bare", str(repo)], check=True)
    old = tmp_path / "old"  # 前の作り：いちばん上に一人麻雀の画面、hanchan/ に4人打ちの画面
    (old / "hanchan").mkdir(parents=True)
    for path in (old / "index.html", old / "data.json", old / "hanchan" / "index.html"):
        path.write_text("前の作り")
    git = lambda *args: subprocess.run(["git", *args], cwd=old, check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("add", "-A")
    git(*publish.AUTHOR, "commit", "-q", "-m", "前の作り")
    git("push", "-q", str(repo), "HEAD:main")
    monkeypatch.setattr(publish, "content", lambda kind, run, goal: (f"{kind}_report.html", {"run": run}))
    publish.publish(runs.PUSH, "push-run", repo=str(repo))
    publish.publish(runs.DISCARD, "discard-run", repo=str(repo))
    out = tmp_path / "out"
    subprocess.run(["git", "clone", "-q", str(repo), str(out)], check=True)
    assert json.loads((out / runs.PUSH / "data.json").read_text()) == {"run": "push-run"}
    assert json.loads((out / runs.DISCARD / "data.json").read_text()) == {"run": "discard-run"}
    names = dict(publish.WATCHED)
    assert json.loads((out / publish.LIST).read_text()) == [
        [runs.DISCARD, names[runs.DISCARD][1]],
        [runs.PUSH, names[runs.PUSH][1]],
    ]
    page = (out / runs.PUSH / "index.html").read_text()
    assert 'data-root="../" data-here="push"' in page and "<title>4人打ちの学習</title>" in page
    assert 'data-root="" data-here=""' in (out / "index.html").read_text()
    assert sorted(os.listdir(out)) == sorted([".git", ".nojekyll", "index.html", publish.LIST, runs.DISCARD, runs.PUSH])


def test_solo_goal_is_kept_in_the_run_folder(tmp_path):
    publish.write_goal(str(tmp_path), 3200)
    assert publish.read_goal(str(tmp_path)) == 3200
    assert publish.read_goal(str(tmp_path / "none")) == 0
