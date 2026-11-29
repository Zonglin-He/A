"""Run the original BUTD-DETR architecture on the proposal-free 3EED setting in Appendix B.1."""
import argparse
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import native
import train_native

REVISION = "10570e0b6826d4a236b18c2c8fac5903866e1c60"
CHECKOUT = native.WORK / "assets/external-baselines/butd-detr"
ROOT = native.RUN / "butd-local-port"
BASE_CONFIGURE = native.configure
LANGUAGE = native.RUNTIME / "data/roberta_base"


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def configure():
    BASE_CONFIGURE()
    # Reuse the benchmark's 3EED reader/evaluator. The model and loss come from BUTD-DETR.
    import_module("utils")
    import_module("src.joint_det_dataset")
    sys.path.insert(0, str(CHECKOUT))
    for mod in ("models.bdetr", "models.losses", "main_utils"):
        module = import_module(mod)
        assert Path(module.__file__).is_relative_to(CHECKOUT), module.__file__
    for mod in ("pointnet2_utils", "pointnet2_modules"):
        module = import_module(mod)
        assert Path(module.__file__).is_relative_to(CHECKOUT), module.__file__


def construct_model():
    from models import bdetr

    tokenizer, roberta = bdetr.RobertaTokenizerFast, bdetr.RobertaModel
    tokenizer_local = SimpleNamespace(from_pretrained=lambda _: tokenizer.from_pretrained(LANGUAGE))
    roberta_local = SimpleNamespace(from_pretrained=lambda _: roberta.from_pretrained(LANGUAGE))
    with patch.object(bdetr, "RobertaTokenizerFast", tokenizer_local), patch.object(bdetr, "RobertaModel", roberta_local):
        return bdetr.BeaUTyDETR(num_class=256, input_feature_dim=0, num_queries=256, num_decoder_layers=6,
                               contrastive_align_loss=True, self_attend=True, butd=False)


def lock():
    from native import UPSTREAM, digest, read, write

    assert revision(CHECKOUT) == REVISION
    assert revision(UPSTREAM) == "843a901f5367a6be5cc484b97c6ecad462961dfa"
    cuda_sources = Path("pointnet2/_ext_src")
    for p in sorted((CHECKOUT / cuda_sources).rglob("*")):
        if p.is_file():
            assert digest(p) == digest(UPSTREAM / p.relative_to(CHECKOUT))
    extension, = (UPSTREAM / "pointnet2").glob("_ext*.so")
    pins = dict(kind="Local reproduction of the Appendix B.1 proposal-free protocol", revision=REVISION,
                code=digest(Path(__file__)), benchmark=revision(UPSTREAM),
                official_spatial_extension=digest(extension), source_split=digest(native.TABLE / "inventory.json"),
                training_loop=digest(Path(train_native.__file__)), inference=digest(Path(native.__file__)),
                roberta=LANGUAGE.resolve().name, rgb=False, point_inputs="XYZ",
                proposals=False, detector_pretrain=False, architecture="Official BUTD-DETR PointNet++ single-scale",
                epochs=100, effective_batch=24, early_selection="held-source input-only Acc@50, mIoU tie-break")
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "port-lock.json"
    if path.exists():
        assert read(path) == pins
    else:
        write(path, pins)
    return pins


def run(mode, source, smoke):
    from native import read, write

    pins = lock()
    native.RUN = train_native.RUN = ROOT
    native.configure = train_native.configure = configure
    native.create_model = train_native.create_model = construct_model
    if mode == "train":
        train_native.train(source, smoke)
        folder = ROOT / ("train-smoke" if smoke else "training") / source
        assert read(folder / "complete.json")["kind"] == ("Smoke" if smoke else "Matched Reproduction")
        write(folder / "port.json", pins)
    elif mode == "predict":
        with patch.object(native, "configure", configure):
            assert read(ROOT / "training" / source / "port.json") == pins
            native.predict(source, 24, 24 if smoke else None)
    else:
        import score

        # The scorer uses the native 3EED evaluator and joins the same baseline predictions.
        score.RUN = ROOT
        score.run(list(native.SOURCES), False, 20000)
        path = ROOT / "scores/results.json"
        values = read(path)
        for mode in ("official", "oriented"):
            for block in ("cross", "six_direction_macro"):
                measures = values[mode][block]
                measures["butd_local_port"] = measures.pop("3eed_matched")
        paired = values["paired"]["six_direction"]
        paired["butd_local_port"] = paired.pop("3eed_matched")
        values["provenance"] = pins
        write(path, values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "predict", "score"))
    parser.add_argument("--source", choices=native.SOURCES, default="waymo")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.mode, args.source, args.smoke)
