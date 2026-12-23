"""ザンルールの Colab のノートブック（学習用・計測用・試験用）が、食い違っていないことの確かめ。

計測用と試験用のノートブックは、学習用のノートブックと準備の部分（ドライブをつなぐ、コードを取る、本体を作る）が同じで、
最後のセルが走らせるジョブだけが違う。片方だけを直して食い違うことがないように、ここで比べる。
"""

import json
import os
from pathlib import Path

COLAB = Path(__file__).resolve().parents[1] / "colab"
TRAIN = "ai_colab_zan.ipynb"
TRAIN2 = "ai_colab_zan2.ipynb"
MEASURE = "ai_colab_zan_measure.ipynb"
TEST = "ai_colab_zan_test.ipynb"
# 学習用（旧）でないノートブックと、それが走らせるジョブ。
OTHERS = {TRAIN2: "job_zan2.sh", MEASURE: "job_zan_measure.sh", TEST: "job_zan_test.sh"}


def _sources(name: str) -> list[str]:
    nb = json.loads((COLAB / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def _after_job_line(cell: str) -> str:
    """最後のセルの、走らせるジョブを決めた後の部分（記録の取り方）。ジョブの名前は、同じ印に替える。"""
    rest = cell[cell.index("if not os.path.exists(job):") :]
    for job in (*OTHERS.values(), "job_zan.sh"):
        rest = rest.replace(job, "JOB")
    return rest


def test_the_other_notebooks_share_the_preparation_with_the_training_notebook():
    train = _sources(TRAIN)
    assert len(train) == 5
    assert 'BRANCH = "main"' in train[2]
    assert 'os.path.join(MJ_REPO, "colab", "job_zan.sh")' in train[4]
    for name, job in OTHERS.items():
        other = _sources(name)
        assert len(other) == 5
        # ドライブをつなぐ、コードを取る、本体を作る：同じ中身。
        assert other[1:4] == train[1:4], name
        # 最後のセル：記録の取り方は同じ。走らせるジョブだけが違う。
        assert _after_job_line(other[4]) == _after_job_line(train[4]), name
        assert f'job = os.path.join(MJ_REPO, "colab", "{job}")\n' in other[4], name
        # 別のジョブへの切り替えを持たない（開いて実行するだけで、決まったジョブだけが走る）。
        assert "MJ_JOB" not in other[4], name
        assert os.access(COLAB / job, os.X_OK), job


def test_the_other_notebooks_are_saved_without_outputs():
    for name in OTHERS:
        nb = json.loads((COLAB / name).read_text(encoding="utf-8"))
        assert nb["metadata"]["accelerator"] == "GPU"
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == []
                assert cell["execution_count"] is None
                compile("".join(cell["source"]), name, "exec")


def test_the_measure_job_reads_the_training_folder_and_writes_only_to_status():
    job = COLAB / "job_zan_measure.sh"
    assert os.access(job, os.X_OK)
    text = job.read_text(encoding="utf-8")
    assert 'python colab/measure_zan.py --run "$MJ_BASE/runs/zan1" --out "$MJ_BASE/status/zan_measure.json"' in text
    assert (COLAB / "measure_zan.py").exists()
