"""学習のフォルダの同期（sync.py）：push・pull・置き場が新しいときに止まること・cycle --sync との組み合わせ。

置き場は手元のフォルダ（DirStore）で代える。S3（R2）そのものには、つながない。"""

import json
import os
from datetime import datetime, timezone

import pytest

pytest.importorskip("torch")

from riichienv.ai import cycle as cy  # noqa: E402
from riichienv.ai import sync as sy  # noqa: E402


def quiet(*_):
    pass


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def bump(path, text):
    """書き換える（更新時刻も確かに変える）。"""
    write(path, text)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


@pytest.fixture
def setup(tmp_path):
    store = sy.DirStore(str(tmp_path / "remote"))
    os.makedirs(store.root)
    a, b = str(tmp_path / "a" / "run"), str(tmp_path / "b" / "run")
    write(os.path.join(a, "learn.pt"), "L1")
    write(os.path.join(a, "gens", "gen_00010.pt"), "G10")
    write(os.path.join(a, "x.tmp"), "half")
    return store, a, b


def test_push_then_pull_copies_the_run(setup):
    store, a, b = setup
    p = sy.push(a, store, log=quiet)
    assert sorted(p.up) == ["gens/gen_00010.pt", "learn.pt"]
    assert sorted(store.list()) == ["gens/gen_00010.pt", "learn.pt"]  # 書きかけ（.tmp）と状態のファイルは上げない
    sy.pull(b, store, log=quiet)
    assert read(os.path.join(b, "gens", "gen_00010.pt")) == "G10" and read(os.path.join(b, "learn.pt")) == "L1"
    # もう一度そろえても、何も動かない
    assert sy.push(a, store, log=quiet).up == [] and sy.pull(b, store, log=quiet).down == []


def test_changes_and_deletions_travel_both_ways(setup):
    store, a, b = setup
    sy.push(a, store, log=quiet)
    sy.pull(b, store, log=quiet)
    bump(os.path.join(b, "learn.pt"), "L2")
    os.remove(os.path.join(b, "gens", "gen_00010.pt"))
    write(os.path.join(b, "gens", "gen_00020.pt"), "G20")
    p = sy.push(b, store, log=quiet)
    assert sorted(p.up) == ["gens/gen_00020.pt", "learn.pt"] and p.delete_remote == ["gens/gen_00010.pt"]
    q = sy.pull(a, store, log=quiet)
    assert sorted(q.down) == ["gens/gen_00020.pt", "learn.pt"] and q.delete_local == ["gens/gen_00010.pt"]
    assert read(os.path.join(a, "learn.pt")) == "L2"
    assert sorted(os.listdir(os.path.join(a, "gens"))) == ["gen_00020.pt"]


def test_push_stops_when_the_store_is_newer(setup):
    store, a, b = setup
    sy.push(a, store, log=quiet)
    sy.pull(b, store, log=quiet)
    bump(os.path.join(b, "learn.pt"), "from b")
    sy.push(b, store, log=quiet)
    bump(os.path.join(a, "learn.pt"), "old a")
    with pytest.raises(sy.SyncConflictError, match="learn.pt"):
        sy.push(a, store, log=quiet)
    assert read(os.path.join(store.root, "learn.pt")) == "from b"  # 何も上書きしていない
    sy.push(a, store, force=True, log=quiet)
    assert read(os.path.join(store.root, "learn.pt")) == "old a"


def test_pull_keeps_local_edits_of_files_deleted_in_the_store(setup):
    store, a, b = setup
    sy.push(a, store, log=quiet)
    sy.pull(b, store, log=quiet)
    os.remove(os.path.join(a, "gens", "gen_00010.pt"))
    sy.push(a, store, log=quiet)
    bump(os.path.join(b, "gens", "gen_00010.pt"), "edited in b")
    assert sy.pull(b, store, log=quiet).delete_local == []
    assert read(os.path.join(b, "gens", "gen_00010.pt")) == "edited in b"


def test_pull_into_a_run_without_state_takes_the_store(setup, tmp_path):
    store, a, b = setup
    sy.push(a, store, log=quiet)
    write(os.path.join(b, "learn.pt"), "stale copy")
    sy.pull(b, store, log=quiet)
    assert read(os.path.join(b, "learn.pt")) == "L1"


def test_settings_from_file_and_environment(tmp_path):
    env_file = tmp_path / "sync.env"
    env_file.write_text(
        "# コメント\nexport MJ_SYNC_ENDPOINT=https://x.example\nMJ_SYNC_BUCKET='mj'\nMJ_SYNC_ACCESS_KEY_ID=id\n",
        encoding="utf-8",
    )
    env = {"MJ_SYNC_ENV_FILE": str(env_file), "MJ_SYNC_BUCKET": "override"}
    s = sy.settings(env)
    assert s["MJ_SYNC_ENDPOINT"] == "https://x.example" and s["MJ_SYNC_BUCKET"] == "override"
    with pytest.raises(sy.SyncConfigError, match="MJ_SYNC_SECRET_ACCESS_KEY"):
        sy.store_for(str(tmp_path / "run"), env)


# ---- 学習（cycle --sync）との組み合わせ。学習の本体（_cycle）は偽物にする ----


def _args(run):
    return ["--run", run, "--updates", "1", "--sync", "--device", "cpu"]


def test_cycle_sync_pulls_runs_and_pushes(setup, monkeypatch):
    store, a, b = setup
    sy.push(a, store, log=quiet)
    monkeypatch.setattr(cy.sy, "store_for", lambda run: store)
    seen = {}

    def fake_cycle(args, cfg, lock, st):
        seen["learn"] = read(os.path.join(args.run, "learn.pt"))  # 始める前に取ってきている
        seen["remote_lock"] = os.path.exists(os.path.join(store.root, "lock.json"))
        bump(os.path.join(args.run, "learn.pt"), "L-new")
        cy.sync_push(args.run, st)
        seen["remote_lock_after_push"] = os.path.exists(os.path.join(store.root, "lock.json"))

    monkeypatch.setattr(cy, "_cycle", fake_cycle)
    cy.main(_args(b))
    assert seen == {"learn": "L1", "remote_lock": False, "remote_lock_after_push": True}
    assert read(os.path.join(store.root, "learn.pt")) == "L-new"
    assert not os.path.exists(os.path.join(store.root, "lock.json"))  # 終わったら置き場の印も消える
    assert os.path.exists(os.path.join(store.root, "cycle_log.jsonl"))


def test_cycle_sync_stops_when_another_machine_holds_the_run(setup, monkeypatch):
    store, a, b = setup
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lock = {"host": "colab-somewhere", "pid": 1, "started": now, "updated": now}
    write(os.path.join(a, "lock.json"), json.dumps(lock))
    sy.push(a, store, log=quiet)
    before = sy.DirStore(store.root).list()
    monkeypatch.setattr(cy.sy, "store_for", lambda run: store)
    monkeypatch.setattr(cy, "_cycle", lambda *a: pytest.fail("印があるのに始めた"))
    with pytest.raises(SystemExit, match="colab-somewhere"):
        cy.main(_args(b))
    assert store.list() == before  # 相手の置き場には何も書かない
