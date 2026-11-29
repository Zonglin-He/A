"""Entry points for the sealed Lean Shared Extent experiment."""
import sys

from pipeline import ARM, HERE, PROTOCOL, RUN, archive, digest, lock, read, setup, write
from pipeline import main as run_pipeline


def main():
    if sys.argv[1:] == ["train"]:
        from train_lean import main as train

        train()
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
