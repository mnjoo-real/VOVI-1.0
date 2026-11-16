"""Wearer-relative direction convention; independent of electrical I2S L/R slots."""
import math

DIRECTION_FRAME = "wearer_mic12_right_mic34_left_v1"
MIC_SIDES = ("RIGHT", "RIGHT", "LEFT", "LEFT")
LEFT_MICS = (3, 4)   # one-based physical microphone numbers
RIGHT_MICS = (1, 2)


def group_powers(powers):
    """Return wearer-left PL and wearer-right PR from MIC1..4 powers."""
    return (powers[2] + powers[3]) / 2, (powers[0] + powers[1]) / 2


def energy_difference(pl, pr):
    return 10.0 * math.log10((pl + 1e-10) / (pr + 1e-10))


def classify(db, threshold):
    return "LEFT" if db > threshold else "RIGHT" if db < -threshold else "CENTER"
