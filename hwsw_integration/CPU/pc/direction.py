"""Wearer-relative direction convention; independent of electrical I2S L/R slots."""
import math

DIRECTION_FRAME = "wearer_mic12_right_mic34_left_v1"
MIC_SIDES = ("RIGHT", "RIGHT", "LEFT", "LEFT")
LEFT_MICS = (3, 4)   # one-based physical microphone numbers
RIGHT_MICS = (1, 2)


# Microphone combinations: name -> (wearer-left mics, wearer-right mics), one-based.
# 2026-10 calibration (MIC/data/10sec_energy, 0.5 m, source at mic height), held-out 3-class accuracy:
# 1_3 = 0.85, all = 0.75, 2_4 = 0.65.
MIC_PAIRS = {"all": (LEFT_MICS, RIGHT_MICS), "1_3": ((3,), (1,)), "2_4": ((4,), (2,))}


def group_powers(powers, mics="all"):
    """Return wearer-left PL and wearer-right PR from MIC1..4 powers for a MIC_PAIRS combination."""
    left, right = MIC_PAIRS[mics]
    return (sum(powers[m - 1] for m in left) / len(left),
            sum(powers[m - 1] for m in right) / len(right))


def energy_difference(pl, pr):
    return 10.0 * math.log10((pl + 1e-10) / (pr + 1e-10))


def classify(db, threshold, offset=0.0):
    """offset = D measured for a CENTER source (mic/fit asymmetry); thresholds sit symmetric around it."""
    db -= offset
    return "LEFT" if db > threshold else "RIGHT" if db < -threshold else "CENTER"
