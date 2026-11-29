"""Bind the frozen fitter before the geometry runtime adds overlapping import paths."""
import argparse
from pathlib import Path

from screen import RUN, digest, read, write
import run as fitter
import matched


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit","predict","score"))
    args = cli.parse_args()
    studies = Path(__file__).resolve().parents[1]
    assert Path(fitter.__file__).parent == studies/"3eed_prior_depth_binding_20261129"
    assert Path(fitter.fit.__code__.co_filename).resolve() == studies/"3eed_tree_direct_table2_20261129/fit.py"
    pins = matched.lock()
    receipt = RUN/"runtime-lock.json"
    proof = dict(matched= pins["code"], entry=digest(Path(__file__)),
                 frozen_driver=digest(Path(fitter.__file__)), frozen_fitter=pins["archive_trainer"])
    if receipt.exists():
        assert read(receipt)==proof
    else:
        write(receipt,proof)
    {"fit":matched.fit,"predict":matched.predict,"score":lambda:matched.score(8)}[args.phase]()


if __name__=="__main__":
    main()
