# Milestone 5.6 listening review

Open http://127.0.0.1:8000/frontend/validation.html using scripts/serve.py.

Review new_pauses (all 88 newly labeled global pauses), f0_comparison (25 examples
across six groups), and rms_top (top 15 plus three first-minute windows). Earlier
128 review selections/clips are retained with refreshed current production fields.
Total: 259 events. Save explicit judgments locally and export annotations
before clearing browser storage. Nothing is sent to a server or automatically judged.

F0 A/B tables display isolated and continuous Hz, reliability fraction, support,
and Hz/percentage differences. Pause tables show old/new gaps/labels, neighbors,
segment-boundary status, eligibility and unchanged D_space. Open the existing
production-renderer preview to inspect current captions at the clip source time.

Production uses global chronological gaps with 89 eligible pauses at the unchanged
0.4599999999999938 s threshold. Production F0 remains isolated: continuous coverage
improvement is technically promising, but listening review is required before any
migration. Single-frame support and low-RMS examples still need scrutiny.

RMS/applause contamination remains unresolved. The maximum RMS interval occurs
at 554.46 s, outside the first minute. Listen to top events and all first-minute
windows; no applause boundaries have been invented and no audio is removed.

milestone_5_6_report.json/.md contain all results and the complete checklist.
Legacy timelines/reports/event package are archived in legacy_milestone_5_5/;
historical milestone_5_5_report files are unchanged. Archive timeline audio URLs
describe the original processed-file location. Current events use a new dataset
fingerprint; old annotations remain tied to their original source.

All generated WAV clips preserve decoded native stereo 44.1 kHz float samples
without DSP. This is engineering listening review, not a formal DHH study or a
claim of perceptual correctness. No Milestone 6 alignment is implemented.
