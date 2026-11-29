"""Run the sealed width experiment with the pinned legacy trainer imports."""
import argparse

import locked_width as study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train-banks","val-banks","train","predict","score"))
    parser.add_argument("--workers",type=int,default=14)
    args=parser.parse_args()
    if args.phase.endswith("-banks"):
        study.banks(args.phase.split("-")[0],args.workers)
        return
    if args.phase in ("predict","score"):
        # Resolve the frozen scorer and fitter before camera setup changes import precedence.
        import run
    getattr(study,args.phase)()


if __name__=="__main__":
    main()
