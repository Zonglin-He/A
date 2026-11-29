"""Bind the matched trainer to its archived ExtentAttention1 registration."""
from pathlib import Path
from unittest.mock import patch

from experiment import ARM, HERE, RUN, archive, digest, lock, read, setup, write

STUDIES = HERE.parent
CONFIG = STUDIES / "3eed_table2_extent_20261129/PROTOCOL.json"
REGISTRATION = STUDIES / "3eed_s5_simplification_20261128/EXTENT_ATTENTION1_REGISTRATION.json"


def archived_protocol():
    cfg = read(CONFIG)
    assert cfg["extent_registration_sha256"] == digest(REGISTRATION)
    assert read(REGISTRATION)["method"] == "extent_attention1"
    return cfg


def main():
    setup()
    lock()
    cfg = archived_protocol()
    receipt = dict(config=digest(CONFIG), archived_registration=digest(REGISTRATION),
                   runner=digest(Path(__file__)), data_lock=digest(RUN/"lock.json"),
                   settings=list(archive.SETTINGS), trainable=160705,
                   steps=cfg["epochs"]*cfg["steps_per_epoch"], batch_size=cfg["batch_size"])
    file = RUN/"training-contract.json"
    if file.is_file():
        assert read(file) == receipt
    else:
        write(file, receipt)
    from run import train
    import fit

    # The historical fitter called the then-active paper registry. Use its exact bytes at the archive path.
    with patch.object(fit, "protocol", archived_protocol):
        train((ARM,))


if __name__ == "__main__":
    main()
