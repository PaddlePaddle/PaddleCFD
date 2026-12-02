"""Process isolation and source provenance shared by the real-data UPT tests."""

import hashlib
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
UPT_DIR = REPO_ROOT / "examples/UPT"
SOURCE_FILES = (
    "examples/UPT/datasets/collators/rans_simformer_nognn_collator.py",
    "ppcfd/models/UPT/encoders/rans_perceiver.py",
    "ppcfd/models/UPT/decoders/rans_perceiver.py",
    "ppcfd/models/UPT/composite/rans_simformer_nognn_sdf_model.py",
    "examples/UPT/trainers/rans_simformer_nognn_sdf_trainer.py",
    "examples/UPT/eval.py",
    "source/UPT/KappaModules/kappamodules/attention/perceiver_attention.py",
)


def make_env(mode, device):
    env = os.environ.copy()
    for key in (
        "FLAGS_enable_pir_api",
        "FLAGS_prim_enable_dynamic",
        "FLAGS_prim_all",
        "FLAGS_use_cinn",
        "FLAGS_print_ir",
        "ENABLE_FALL_BACK",
        "STRICT_MODE",
    ):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=str(device), PYTHONUNBUFFERED="1")
    if mode in ("cinn", "cinn_full"):
        env.update(
            FLAGS_enable_pir_api="true",
            FLAGS_prim_enable_dynamic="true",
            FLAGS_prim_all="true",
            FLAGS_use_cinn="true",
            FLAGS_print_ir="false",
            ENABLE_FALL_BACK="1",
            STRICT_MODE="0",
        )
    return env


def source_manifest():
    return {name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
