"""P4 inference using the measured two-yaw symmetric reconstruction objective."""
from reconstruction import ARMS, bind_frame, reconstruct


def predict(frame, replies):
    box, _ = reconstruct(*bind_frame(frame, replies), ARMS["joint_two"])
    return {"box": box}
