import inspect
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_speed_loader_accepts_lower_upper_position() -> None:
    from speed.speed_inference import load_speed_model

    assert "lower_upper_position" in inspect.signature(load_speed_model).parameters


def test_olmes_hf_speed_args_include_lower_upper_position() -> None:
    source = (ROOT / "olmes" / "oe_eval" / "models" / "eleuther_huggingface.py").read_text(
        encoding="utf-8"
    )

    assert '"lower_upper_position"' in source
    assert "load_speed_model(pretrained, **speed_kwargs)" in source


def test_eval_it_passes_lower_upper_position_to_downstream() -> None:
    source = (ROOT / "scripts" / "internal" / "eval_IT_impl.sh").read_text(encoding="utf-8")

    assert "RESOLVED_LOWER_UPPER_POSITION" in source
    assert "--lower_upper_position" in source


def test_paper_cli_rejects_an_unknown_cutoff_without_downloading() -> None:
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "paper.sh"), "inspect", "k17"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "k24-bos" in result.stderr
