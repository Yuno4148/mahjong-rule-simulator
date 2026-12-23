"""ザンルールの Colab のノートブック2つ（学習用・計測用）が、食い違っていないことの確かめ。

計測用のノートブックは、学習用のノートブックと準備の部分（ドライブをつなぐ、コードを取る、本体を作る）が同じで、
最後のセルが走らせるジョブだけが違う。片方だけを直して食い違うことがないように、ここで比べる。
"""

import json
import os
from pathlib import Path

COLAB = Path(__file__).resolve().parents[1] / "colab"
TRAIN = "ai_colab_zan.ipynb"
MEASURE = "ai_colab_zan_measure.ipynb"


def _sources(name: str) -> list[str]:
    nb = json.loads((COLAB / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def _after_job_line(cell: str) -> str:
    """最後のセルの、走らせるジョブを決めた後の部分（記録の取り方）。ジョブの名前は、同じ印に替える。"""
    rest = cell[cell.index("if not os.path.exists(job):") :]
    return rest.replace("job_zan_measure.sh", "JOB").replace("job_zan.sh", "JOB")


def test_the_measure_notebook_shares_the_preparation_with_the_training_notebook():
    train, measure = _sources(TRAIN), _sources(MEASURE)
    assert len(train) == len(measure) == 5
    # ドライブをつなぐ、コードを取る、本体を作る：同じ中身。
    assert measure[1:4] == train[1:4]
    assert 'BRANCH = "main"' in train[2]
    # 最後のセル：記録の取り方は同じ。走らせるジョブだけが違う。
    assert _after_job_line(measure[4]) == _after_job_line(train[4])
    assert 'os.path.join(MJ_REPO, "colab", "job_zan.sh")' in train[4]
    assert 'job = os.path.join(MJ_REPO, "colab", "job_zan_measure.sh")\n' in measure[4]
    # 計測用は、別のジョブへの切り替えを持たない（開いて実行するだけで、計測だけが走る）。
    assert "MJ_JOB" not in measure[4]


def test_the_measure_notebook_is_saved_without_outputs():
    nb = json.loads((COLAB / MEASURE).read_text(encoding="utf-8"))
    assert nb["metadata"]["accelerator"] == "GPU"
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            compile("".join(cell["source"]), MEASURE, "exec")


def test_the_measure_job_reads_the_training_folder_and_writes_only_to_status():
    job = COLAB / "job_zan_measure.sh"
    assert os.access(job, os.X_OK)
    text = job.read_text(encoding="utf-8")
    assert 'python colab/measure_zan.py --run "$MJ_BASE/runs/zan1" --out "$MJ_BASE/status/zan_measure.json"' in text
    assert (COLAB / "measure_zan.py").exists()
