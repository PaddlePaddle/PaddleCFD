"""Test-only entry: compile the UPT tensor model while retaining its native trainer."""

import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    upt = Path(__file__).resolve().parents[3] / "examples/UPT"
    os.chdir(upt)
    sys.path.insert(0, str(upt))
    import main_train
    import paddle
    from trainers.base.sgd_trainer import SgdTrainer

    original_wrap = SgdTrainer.wrap_compile

    def wrap(self, ddp_model):
        signature = hashlib.sha256()
        tensors = []
        for name, value in sorted(ddp_model.model.state_dict().items()):
            value = value.detach().cpu().numpy()
            signature.update(name.encode("utf-8"))
            signature.update(str(value.dtype).encode("ascii"))
            signature.update(str(value.shape).encode("ascii"))
            signature.update(value.tobytes())
            tensors.append({"name": name, "shape": list(value.shape), "dtype": str(value.dtype)})
        output = Path(os.environ["UPT_RUN_OUTPUT"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "initialization_signature.json").write_text(
            json.dumps({"sha256": signature.hexdigest(), "tensor_count": len(tensors), "tensors": tensors}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        if self.compiler != "cinn":
            return original_wrap(self, ddp_model)
        self.logger.info("UPT full-graph tensor-model compilation; batch preparation and loss remain outside")
        ddp_model.model = paddle.jit.to_static(ddp_model.model, backend="CINN", full_graph=True)
        return ddp_model

    SgdTrainer.wrap_compile = wrap
    try:
        main_train.main()
    finally:
        SgdTrainer.wrap_compile = original_wrap


if __name__ == "__main__":
    main()
