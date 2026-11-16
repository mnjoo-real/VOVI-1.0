import numpy as np
from pc.protocol import FRAME_BYTES, bitunpack_ssd1306
from pc.render import render_caption, render_emotion_direction
from pc.server import DirectionEstimator


def test_korean_caption_and_two_oled_images():
    a = render_caption('발표를 시작하겠습니다. 중요한 내용입니다!',
                       [{'text': '발표를 시작하겠습니다. ', 'weight': 400},
                        {'text': '중요한 내용입니다', 'weight': 700, 'emphasis': True}])
    b = render_emotion_direction('surprise', 'LEFT', 5.0)
    assert len(a) == FRAME_BYTES and len(b) == FRAME_BYTES
    assert bitunpack_ssd1306(a).getbbox()
    assert bitunpack_ssd1306(b).getbbox()
    assert a != b


def test_direction_from_wearer_right_mic_group():
    est = DirectionEstimator(threshold_db=3, floor=.008)
    loud = np.full((256, 2), 5000, dtype=np.int16)
    quiet = np.full((256, 2), 500, dtype=np.int16)
    for _ in range(10):
        est.feed(0, loud)
        est.feed(1, quiet)
    direction, db = est.direction()
    assert direction == 'RIGHT' and db < -3


def test_direction_silence_unknown():
    est = DirectionEstimator()
    silence = np.zeros((256, 2), dtype=np.int16)
    for _ in range(8):
        est.feed(0, silence)
        est.feed(1, silence)
    assert est.direction()[0] == 'UNKNOWN'
