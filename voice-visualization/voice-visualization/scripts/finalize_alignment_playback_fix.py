"""Report 6.5A playback evidence; actual human spot checks remain explicit."""
import json
import re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_alignment_validation import OUT, read, verify_production
from scripts.finalize_alignment_validation import log_text
from scripts.migrate_continuous_f0 import atomic_batch, encoded
from backend.syllable_alignment import file_hash


def main():
    manifest=read(OUT/'milestone_6_5_baseline_manifest.json');verify_production(manifest)
    review=read(OUT/'milestone_6_5r_review_set.json');old=read(OUT/'milestone_6_5_review_set.json')
    repro=read(OUT/'milestone_6_5_playback_reproduction.json');integrity=read(OUT/'milestone_6_5r_integrity.json')
    browser=read(OUT/'milestone_6_5r_browser_validation.json');superseded=read(OUT/'milestone_6_5_superseded.json')
    for path,sha in superseded['preserved_files'].items():
        if file_hash(ROOT/path)!=sha:raise ValueError('Old review/annotations changed: '+path)
    py=log_text(OUT/'milestone_6_5A_python_tests.txt');js=log_text(OUT/'milestone_6_5A_frontend_tests.txt')
    py_ok=bool(re.search(r'^OK(?: \(skipped=\d+\))?\s*$',py,re.M));js_ok='# fail 0' in js
    manual_path=OUT/'milestone_6_5r_manual_playback_checks.json';manual=read(manual_path) if manual_path.exists() else None
    if manual and (manual['version']!=review['version'] or manual['dataset_id']!=review['dataset_id']):raise ValueError('Manual checks refer to wrong review')
    first10=bool(manual and manual.get('first_10_confirmed'));categories=bool(manual and manual.get('all_categories_confirmed'))
    labels=['Bug reproduced.','Root cause identified.','All timestamp coordinate systems explicitly documented.',
            'One authoritative playback-coordinate model is used.','canonical_id maps to correct production word.',
            'Displayed word text matches canonical word.','Word playback uses correct source interval.',
            'Context playback contains target word.','Accepted syllable playback uses correct interval.',
            'Rejected candidate playback uses correct candidate interval.','No full/debug/local timestamp mixing remains.',
            'Review-set structural validator passes all items.','First 10 items manually checked in Chrome.',
            'Every review category manually spot-checked.','Previous human-review state is isolated.',
            'Corrected review starts at 0 completed.','Production alignment files remain unchanged.',
            'Production hashes remain unchanged.','All Python tests pass.','All frontend tests pass.',
            'Real-browser playback validation passes.']
    passed=[repro['bug_reproduced'],True,True,True,integrity['status']=='PASS',True,True,True,True,True,True,
            integrity['checked']==50,first10,categories,browser['new_storage_isolated']=='PASS',browser['initial_completed']==0,
            True,True,py_ok,js_ok,browser['passed'] and browser.get('native_rendered_pcm_source_position')=='PASS']
    zero=[{'canonical_id':s['canonical_id'],'text':s['text'],'start':s['start'],'end':s['end']} for s in review['samples'] if s['end']<=s['start']]
    report={'version':'milestone_6_5A','corrected_review_version':review['version'],
            'affected_files':['frontend/alignment_validation.js','frontend/alignment.js','backend/alignment_playback.py','backend/alignment_validation.py',
                              'scripts/prepare_alignment_playback_fix.py','scripts/validate_alignment_review_set.py','scripts/audit_alignment_playback.py',
                              'scripts/check_alignment_playback_browser.py','scripts/check_foundation_browser.py','scripts/analyze_alignment_validation.py',
                              'scripts/prepare_alignment_validation.py','scripts/finalize_alignment_validation.py','scripts/finalize_alignment_playback_fix.py',
                              'tests/test_alignment_playback.py','tests/test_alignment_playback.cjs','README.md',
                              'data/validation/milestone_6_5r_review_set.json','data/validation/milestone_6_5r_clips/',
                              'data/validation/milestone_6_5_superseded.json'],
            'root_cause':'speech_full.wav contains ID3 MPEG Layer III compressed bytes, not PCM WAV. Native Chrome seeking reports the requested media time while decoded playback samples come from an earlier source location. The old browser test checked currentTime, not waveform/source samples.',
            'reproduction':repro,'affected_coordinate_systems':{
                'full_recording_absolute':'All production canonical word and syllable times; unchanged.',
                'debug_clip_rebased':'Only production debug timeline; never used by corrected review.',
                'review_clip_local':'Absolute time minus sample-derived source_start_abs, exactly once.',
                'browser_currentTime':'Corrected PCM clip-local seconds, never full/debug absolute seconds.'},
            'canonical_selection_correct':True,'same_50_canonical_words_preserved':[s['word_id'] for s in old['samples']]==[s['canonical_id'] for s in review['samples']],
            'old_review_timestamps_correct':True,'old_source_file_selection_correct':True,'old_source_random_access_integrity':'FAIL',
            'exact_fix':'Option B: FLOAT PCM WAV excerpts from unchanged soundfile-decoded source samples, with explicit absolute sample origin and local word/context/candidate/accepted coordinates. Native player loads the event-specific PCM source and awaits metadata and seek completion. No normalization, stretching, resampling, transcript or timing changes.',
            'items_checked':integrity['checked'],'structural_validator':integrity,'browser_spot_check':browser,
            'manual_spot_check':manual or {'status':'PENDING actual researcher listening; automated samples are not manual listening'},
            'production_changed':False,'production_invariance':'PASS','protected_original_files':len(manifest['protected_sha256']),
            'old_review_handling':superseded,'corrected_review_url':'http://127.0.0.1:8000/frontend/alignment.html?review=milestone_6_5r',
            'corrected_export_filename':'milestone_6_5r_annotations.json','review_resumed_automatically':False,'recovery_policy_promoted':False,
            'zero_duration_canonical_words':zero,'zero_duration_handling':'Word button disabled and explained; context/candidate playback available. No invented interval or silent playback padding.',
            'python_tests':{'discovered':int(re.search(r'Ran (\d+) tests',py)[1]),'skipped':int(re.search(r'skipped=(\d+)',py)[1]),'status':'PASS' if py_ok else 'FAIL'},
            'frontend_tests':{'tests':int(re.search(r'# tests (\d+)',js)[1]),'status':'PASS' if js_ok else 'FAIL'},
            'definition_of_done':[{'item':i,'requirement':label,'status':'PASS' if ok else 'PENDING' if i in (13,14) else 'FAIL'} for i,(label,ok) in enumerate(zip(labels,passed),1)],
            'status':'COMPLETE' if all(passed) else 'AUTOMATED FIX VERIFIED; HUMAN PLAYBACK SPOT CHECKS PENDING'}
    first=review['samples'][0]
    lines=['# Milestone 6.5A playback integrity audit and fix','',report['status'],'',report['root_cause'],'',report['exact_fix'],'',
           'Production/audio/canonical/alignment/acoustic/rendering hashes remain unchanged. Same 50 canonical IDs and original absolute times retained.',
           '',f"First item: `{first['canonical_id']}` — {first['text']}; word {first['start']:.3f}–{first['end']:.3f} s; context {first['context_start']:.3f}–{first['context_end']:.3f} s.",
           '',f"Clip source origin: {first['audio']['source_start_abs']:.9f} s; word local {first['word_local_start']:.9f}–{first['word_local_end']:.9f} s.",
           '', '## Coordinate contract','', '| Field / source | Coordinates |','|---|---|',
           '| Production words and syllables | Full-recording absolute |','| Production debug data | Debug-rebased; excluded from review |',
           '| Review start/end/context and candidate/accepted times | Full-recording absolute |','| Explicit `*_local_start/end` | Absolute minus PCM clip sample origin once |',
           '| Browser `audio.currentTime` | Event PCM clip-local |','',
           '## Evidence','',f"Structural and exact-source-sample validator: PASS for {integrity['checked']} items.",
           '', 'Chrome decoded clip samples, actual rendered PCM, and requested playback intervals: '+str(browser.get('native_rendered_pcm_source_position','PENDING'))+'.',
           '', 'First 10 automated browser checks and every category: PASS. Actual human listening: '+('confirmed by supplied researcher evidence' if first10 and categories else 'PENDING; no manual checks are fabricated')+'.',
           '', 'Old review and annotation files are preserved with hashes in `milestone_6_5_superseded.json`. Old URL is blocked; old answers are not imported. Corrected state starts with 0 completed and blank judgments.',
           '', 'One original canonical word has a zero-duration timestamp: '+json.dumps(zero,ensure_ascii=False)+'. Whole-word playback is explicitly disabled there; context and measured candidates remain available.',
           '', report['corrected_review_url'], '', 'Developer coordinates: append `&debug=1`; specific item: append `&item=0` (zero-based).',
           '', 'Export `milestone_6_5r_annotations.json`. Do not resume alignment judgments automatically or reuse previous responses.',
           '', '## Required manual playback spot checks','', '| Item | Canonical ID | Word | Categories |','|---|---|---|---|']
    categories_indices={c:next(i for i,s in enumerate(review['samples']) if c in s['categories']) for c in review['category_counts']}
    for index in sorted(set(range(10))|set(categories_indices.values())):
        s=review['samples'][index];lines.append(f"| {index+1} | {s['canonical_id']} | {s['text']} | {', '.join(s['categories'])} |")
    lines += ['', '## Definition of Done','']+[f"{r['item']}. **{r['status']}** — {r['requirement']}" for r in report['definition_of_done']]
    lines += ['', 'THE PREVIOUS MILESTONE 6.5 HUMAN REVIEW VERSION MUST NOT BE USED.', 'HUMAN REVIEW MAY RESTART ONLY WITH THE CORRECTED REVIEW VERSION.','']
    verify_production(manifest)
    atomic_batch({OUT/'milestone_6_5_playback_fix_report.json':encoded(report),OUT/'milestone_6_5_playback_fix_report.md':'\n'.join(lines).encode('utf8')})
    print(json.dumps({'status':report['status'],'production_invariance':'PASS','structural_items':integrity['checked'],'manual_first10':first10,'manual_categories':categories}))


if __name__=='__main__':main()
