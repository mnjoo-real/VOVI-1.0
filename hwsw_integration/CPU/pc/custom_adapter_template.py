"""Template for replacing the stand-alone Whisper heuristic with actual VoVi AI.

The referenced user's original code (backend/live.py, trained SER checkpoint,
VA→emoji map) is not bundled in these uploaded files. This is an explicit
integration interface, not a fabricated implementation of those models.

To use: copy/rename and implement create() so it returns an object whose
feed(samples, sequence, final=False) returns event dicts as described below.
Then start server with --backend adapter --adapter pc.my_adapter:create
"""


def create():
    # Example of the EXPECTED result returned by your adapter feed(...) function:
    # [{
    #   'text': '오늘 발표는 정말 중요합니다!',     # canonical transcript, not changed by styling
    #   'final': True,                         # False for revisable partial
    #   'emotion': 'happiness',                # trained SER label
    #   'style_tokens': [
    #       {'text': '오늘 발표는 ', 'weight': 400},
    #       {'text': '정말 중요합니다', 'weight': 700, 'emphasis': True},
    #   ]
    # }]
    # Your code must keep alignment results and original transcript unchanged.
    # If implementing older backend.LiveSession, feed(samples, sequence, final=False)
    # is the documented signature. Constructor/result schema is NOT present here.
    raise NotImplementedError('Connect the actual VoVi live backend and SER checkpoint here')
