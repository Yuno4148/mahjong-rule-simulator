"""端末の切り替え：作業場所の設定の分離（K1）・どの端末でも読める保存（K2）・使用中の印（K3）・コードの版（K4）。"""

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from riichienv.ai import checkpoint as ckpt_mod  # noqa: E402
from riichienv.ai import evaluate, report  # noqa: E402
from riichienv.ai import lock as lock_mod  # noqa: E402
from riichienv.ai import outcome as outcome_mod  # noqa: E402
from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.checkpoint import load_checkpoint, save_checkpoint, to_cpu  # noqa: E402
from riichienv.ai.config import WORKPLACE_FIELDS, AiConfig, without_workplace  # noqa: E402
from riichienv.ai.features import Normalizer  # noqa: E402
from riichienv.ai.lock import LockedError, RunLock  # noqa: E402

SMALL = {
    "width": 32,
    "layers": 1,
    "heads": 2,
    "ff": 64,
    "n_envs": 8,
    "batch_decisions": 200,
    "epochs": 1,
    "minibatch_turns": 64,
    "eval_every": 0,
    "save_every": 1,
    "snapshot_every": 1,
    "max_memory_gb": 0.0,
    "device": "cpu",
}
ARCH = ["--width", "32", "--layers", "1", "--heads", "2", "--ff", "64", "--batch-decisions", "200"]
ARCH += ["--epochs", "1", "--minibatch-turns", "64", "--eval-every", "0", "--save-every", "1"]
ARCH += ["--max-memory-gb", "0"]


def cfg_of(**kw) -> AiConfig:
    return AiConfig(**{**SMALL, **kw})


def prepare(folder) -> str:
    os.makedirs(folder, exist_ok=True)
    Normalizer().save(os.path.join(folder, "normalization.json"))
    return str(folder)


def read_log(folder):
    with open(os.path.join(folder, "log.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def quiet(*_):
    pass


def all_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from all_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from all_tensors(v)


# ---- K1. 作業場所の設定 ----


def test_workplace_fields_are_defined_in_one_place_and_reset_to_defaults():
    assert set(WORKPLACE_FIELDS) == {"device", "rollout_device", "torch_threads", "n_envs", "lock_timeout_min"}
    saved = AiConfig(device="cuda", rollout_device="cpu", torch_threads=3, n_envs=7, lock_timeout_min=1.0, lr=0.5)
    reset = without_workplace(saved.__dict__ | {})
    defaults = AiConfig()
    assert reset.workplace() == defaults.workplace() and reset.device == "auto" and reset.rollout_device == "same"
    assert reset.lr == 0.5  # 学習の設定は引き継ぐ


def test_resume_uses_this_terminals_workplace_settings_not_saved_ones(tmp_path):
    run = prepare(tmp_path / "run")
    train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    # 別の端末（GPU あり）で保存した、という形に書き換える
    path = os.path.join(run, "checkpoint.pt")
    payload = load_checkpoint(path)
    payload["config"].update(device="cuda", rollout_device="cuda", n_envs=64, torch_threads=9)
    torch.save(payload, path)
    args = ["--out", run, "--resume", "--max-updates", "1", *ARCH]
    # 指定なし：device は auto（このクラウドには GPU がないので cpu）、n_envs は既定値
    train_mod.main(args + ["--n-envs", "8"])
    start = [r for r in read_log(run) if r.get("event") == "start"][-1]
    assert start["resume"] is True
    assert start["workplace"]["device"] == "auto" and start["workplace"]["rollout_device"] == "same"
    assert start["workplace"]["torch_threads"] == 0 and start["workplace"]["n_envs"] == 8
    assert start["device"] == "cpu" and start["rollout_device"] == "cpu" and start["host"] and start["pid"] > 0
    # 指定あり：device を変えて、推論の場所を分けても続けられる
    train_mod.main(args + ["--n-envs", "4", "--device", "cpu", "--rollout-device", "cpu", "--torch-threads", "1"])
    start = [r for r in read_log(run) if r.get("event") == "start"][-1]
    assert start["workplace"]["n_envs"] == 4 and start["workplace"]["torch_threads"] == 1
    assert load_checkpoint(path)["state"]["updates"] == 3  # 3回の実行で、1回ずつ進んだ


def test_start_is_recorded_on_every_process_start(tmp_path):
    run = prepare(tmp_path / "run")
    train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    train_mod.train(cfg_of(), run, resume=True, max_updates=1, log=quiet)
    starts = [r for r in read_log(run) if r.get("event") == "start"]
    assert [s["resume"] for s in starts] == [False, True]
    assert starts[0]["workplace"] == cfg_of().workplace()


# ---- K2. どの端末でも読める保存 ----


def test_to_cpu_moves_nested_tensors_and_keeps_the_rest():
    obj = {"a": torch.ones(2), "b": [torch.zeros(1), (torch.ones(1), 3)], "c": "x", "d": {"e": None}}
    out = to_cpu(obj)
    assert all(t.device.type == "cpu" for t in all_tensors(out))
    assert out["c"] == "x" and out["b"][1][1] == 3 and out["d"] == {"e": None}


def test_save_calls_to_cpu_for_every_saved_file(tmp_path, monkeypatch):
    calls = []
    real = ckpt_mod.to_cpu
    monkeypatch.setattr(ckpt_mod, "to_cpu", lambda o: calls.append(1) or real(o))
    run = prepare(tmp_path / "run")
    cfg = cfg_of(gen_every=1)
    train_mod.train(cfg, run, max_updates=2, log=quiet)
    outcome_mod.save_outcome(
        os.path.join(run, "outcome.pt"), outcome_mod.OutcomeModel.from_config(cfg), cfg, Normalizer()
    )
    assert len(calls) >= 4  # checkpoint・番号つきの写し・世代・outcome
    names = ["checkpoint.pt", "outcome.pt"] + [f"snapshots/{n}" for n in os.listdir(run + "/snapshots")]
    names += [f"generations/{n}" for n in os.listdir(run + "/generations")]
    for name in names:
        payload = torch.load(os.path.join(run, name), map_location="cpu", weights_only=False)
        tensors = list(all_tensors(payload))
        assert tensors and all(t.device.type == "cpu" for t in tensors), name
    assert not [n for n in os.listdir(run) if n.endswith(".tmp")]


# ---- K3. 使用中の印 ----


def _write_lock(run, host, pid, minutes_ago):
    t = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(lock_mod.lock_path(run), "w", encoding="utf-8") as f:
        json.dump({"host": host, "pid": pid, "started": t, "updated": t}, f)


def test_lock_is_placed_updated_and_removed(tmp_path):
    run = str(tmp_path / "run")
    with RunLock(run, 15.0) as lock:
        data = lock_mod.read_lock(run)
        assert data["host"] == lock_mod.hostname() and data["pid"] == os.getpid()
        assert set(data) == {"host", "pid", "started", "updated"}
        lock.data["updated"] = "2000-01-01T00:00:00Z"
        lock.touch()
        assert lock_mod.read_lock(run)["updated"] != "2000-01-01T00:00:00Z"
    assert lock_mod.read_lock(run) is None


def test_fresh_lock_of_another_host_stops_start_and_old_one_does_not(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    _write_lock(run, "other-pc", 123, minutes_ago=1)
    with pytest.raises(LockedError) as e:
        RunLock(run, 15.0).__enter__()
    assert "other-pc" in str(e.value) and "最後の更新" in str(e.value)
    assert lock_mod.read_lock(run)["host"] == "other-pc"  # 止まったときは印に触らない
    _write_lock(run, "other-pc", 123, minutes_ago=30)  # 古い印は、置き換えて始められる
    lines = []
    with RunLock(run, 15.0, log=lines.append):
        assert lock_mod.read_lock(run)["host"] == lock_mod.hostname()
    assert any("古い" in s for s in lines)
    _write_lock(run, "other-pc", 123, minutes_ago=3)  # 目安の分数は設定で変えられる
    with RunLock(run, 2.0):
        pass


def test_same_host_lock_depends_on_whether_the_process_is_alive(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    _write_lock(run, lock_mod.hostname(), os.getpid(), minutes_ago=0)  # 生きている（自分）
    with pytest.raises(LockedError):
        RunLock(run, 15.0).__enter__()
    _write_lock(run, lock_mod.hostname(), 2**22 + 12345, minutes_ago=0)  # 落ちた実行の印
    with RunLock(run, 15.0):
        pass


def test_train_stops_on_lock_and_take_over_and_removes_lock_at_end(tmp_path):
    run = prepare(tmp_path / "run")
    _write_lock(run, "other-pc", 123, minutes_ago=1)
    with pytest.raises(LockedError):
        train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    assert not os.path.exists(os.path.join(run, "log.jsonl"))  # 何も書いていない
    with pytest.raises(SystemExit) as e:
        train_mod.main(["--out", run, "--max-updates", "1", *ARCH])
    assert e.value.code == lock_mod.EXIT_LOCKED
    train_mod.main(["--out", run, "--max-updates", "1", "--take-over", *ARCH])
    assert lock_mod.read_lock(run) is None  # 終わると印が外れる
    assert os.path.exists(os.path.join(run, "checkpoint.pt"))
    _write_lock(run, "other-pc", 123, minutes_ago=60)  # 古ければ始められる
    train_mod.train(cfg_of(), run, resume=True, max_updates=1, log=quiet)
    assert lock_mod.read_lock(run) is None


def test_train_touches_lock_each_update_and_releases_on_errors(tmp_path, monkeypatch):
    run = prepare(tmp_path / "run")
    touched = []
    real = lock_mod.RunLock.touch
    monkeypatch.setattr(lock_mod.RunLock, "touch", lambda self: touched.append(1) or real(self))
    train_mod.train(cfg_of(), run, max_updates=3, log=quiet)
    assert len(touched) >= 3
    # 時間切れ・メモリの上限・途中のエラーでも、印は外れる
    with pytest.raises(train_mod.MemoryLimitError):
        train_mod.train(cfg_of(max_memory_gb=0.001), run, resume=True, max_updates=3, log=quiet)
    assert lock_mod.read_lock(run) is None
    monkeypatch.setattr(train_mod.Trainer, "update_once", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        train_mod.train(cfg_of(), run, resume=True, max_updates=1, log=quiet)
    assert lock_mod.read_lock(run) is None


def test_outcome_checks_the_lock_but_evaluate_and_report_do_not(tmp_path):
    run = prepare(tmp_path / "run")
    train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    _write_lock(run, "other-pc", 123, minutes_ago=1)
    small = ["--games", "2", "--outcome-epochs", "1", *ARCH[:8]]
    with pytest.raises(SystemExit) as e:
        outcome_mod.main(["--run", run, *small])
    assert "other-pc" in str(e.value) and not os.path.exists(os.path.join(run, "outcome.pt"))
    assert lock_mod.read_lock(run)["host"] == "other-pc"
    evaluate.main(["--run", run, "--games", "2", "--multi-games", "0", "--device", "cpu"])
    report.main(["--run", run])
    assert lock_mod.read_lock(run)["host"] == "other-pc"  # 印を見ない・触らない
    outcome_mod.main(["--run", run, "--take-over", *small])
    assert os.path.exists(os.path.join(run, "outcome.pt")) and lock_mod.read_lock(run) is None


# ---- K4. コードの版の照らし合わせ ----


def test_archived_commit_reads_substituted_file_only(tmp_path):
    p = tmp_path / "_commit.txt"
    p.write_text("$Format:%H$\n", encoding="ascii")  # git の作業ツリーのまま（置き換わっていない）
    assert ckpt_mod.archived_commit(str(p)) is None
    p.write_text("0123456789abcdef0123456789abcdef01234567\n", encoding="ascii")
    assert ckpt_mod.archived_commit(str(p)) == "0123456789abcdef0123456789abcdef01234567"
    assert ckpt_mod.archived_commit(str(tmp_path / "none")) is None


def test_code_commit_falls_back_to_archived_commit_without_git(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(ckpt_mod.subprocess, "run", no_git)
    monkeypatch.setattr(ckpt_mod, "archived_commit", lambda *a: "a" * 40)
    assert ckpt_mod.code_commit() == "a" * 40
    monkeypatch.setattr(ckpt_mod, "archived_commit", lambda *a: None)
    assert ckpt_mod.code_commit() == "unknown"


def test_git_archive_writes_commit_into_the_file(tmp_path):
    """.gitattributes の export-subst で、git archive のコード一式に番号が入る（リポジトリの作業ツリーで確かめる）。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "src/riichienv/ai/_commit.txt"],
            cwd=root,
            capture_output=True,
            check=False,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git の作業ツリーではない")
    if tracked.returncode != 0:
        pytest.skip("_commit.txt がまだコミットされていない")
    archive = tmp_path / "code.tar"
    subprocess.run(["git", "archive", "-o", str(archive), "HEAD", "src/riichienv/ai/_commit.txt"], cwd=root, check=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(tmp_path)], check=True)
    got = ckpt_mod.archived_commit(str(tmp_path / "src/riichienv/ai/_commit.txt"))
    assert got == head.stdout.strip()


def test_resume_warns_when_commit_differs_and_not_otherwise(tmp_path, monkeypatch):
    run = prepare(tmp_path / "run")
    monkeypatch.setattr(train_mod, "code_commit", lambda: "aaa")
    monkeypatch.setattr(ckpt_mod, "code_commit", lambda: "aaa")
    train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    lines = []
    train_mod.train(cfg_of(), run, resume=True, max_updates=1, log=lines.append)  # 同じ版：警告なし
    assert not any("警告：保存のコード" in s for s in lines)  # 同時に進める対局の数の警告とは別
    assert not [r for r in read_log(run) if r.get("event") == "commit_mismatch"]
    monkeypatch.setattr(train_mod, "code_commit", lambda: "bbb")  # 版が違う：警告するが、止めない
    train_mod.train(cfg_of(), run, resume=True, max_updates=1, log=lines.append)
    assert any("警告" in s and "aaa" in s and "bbb" in s for s in lines)
    row = [r for r in read_log(run) if r.get("event") == "commit_mismatch"][-1]
    assert row["saved_commit"] == "aaa" and row["commit"] == "bbb"
    assert load_checkpoint(os.path.join(run, "checkpoint.pt"))["state"]["updates"] == 3  # 続きは動いた


def test_save_checkpoint_records_commit(tmp_path):
    run = prepare(tmp_path / "run")
    train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    assert load_checkpoint(os.path.join(run, "checkpoint.pt"))["commit"] == ckpt_mod.code_commit()
    assert callable(save_checkpoint)


def test_report_ignores_start_rows_and_shows_commit_mismatch(tmp_path, monkeypatch):
    run = prepare(tmp_path / "run")
    monkeypatch.setattr(train_mod, "code_commit", lambda: "aaa")
    monkeypatch.setattr(ckpt_mod, "code_commit", lambda: "aaa")
    train_mod.train(cfg_of(), run, max_updates=1, log=quiet)
    monkeypatch.setattr(train_mod, "code_commit", lambda: "bbb")
    train_mod.train(cfg_of(), run, resume=True, max_updates=1, log=quiet)
    rows = report.read_jsonl(os.path.join(run, "log.jsonl"))
    notes = report._notes([r for r in rows if "event" not in r], [], [r for r in rows if "event" in r], 5.0)
    assert len(notes) == 1 and notes[0].startswith("!V") and "aaa" in notes[0] and "bbb" in notes[0]
