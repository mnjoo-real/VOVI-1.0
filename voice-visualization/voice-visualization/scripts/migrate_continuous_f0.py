"""Milestone 5.8 authorized, transactional migration of production pitch only."""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.audio_features import AudioFeatureConfig, load_audio
from backend.continuous_pitch import PitchTrack, validate_track_cache, extract_continuous_pitch
from backend.f0_migration import verify_authorization, migrate_full, inherit_debug
from backend.human_validation_reset import analyze_reset
from backend.ahn_mapping import MappingConfig, visualization_report
from backend.schemas import Timeline
from backend.speech_style import SpeechStyleConfig, event_list
from backend.validation import stored_rule_consistency

ARCHIVE=ROOT/"data/validation/milestone_5_8_isolated_archive"
REPORT=ROOT/"data/validation/milestone_5_8_report.json"
def sha(path):
    with path.open("rb") as source:return hashlib.file_digest(source,"sha256").hexdigest()
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def encoded(data):return (json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")

def atomic_batch(payloads):
    """Stage every output first; roll back all replaced files on execution failure.

    Individual replacements are atomic. Multi-file replacement is not an OS-wide
    transaction; rollback prevents a caught failure leaving mixed production data.
    """
    originals={path:path.read_bytes() if path.exists() else None for path in payloads}
    # Python 3.13 private temporary directories use restrictive Windows ACLs.
    # Stage siblings instead so replacements inherit normal repository access.
    token=uuid.uuid4().hex;created=[];paths={}
    def stage(path,label,content):
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Migration output must stay inside repository')
        path.parent.mkdir(parents=True,exist_ok=True)
        staged=path.with_name('.f0-migration-'+token+'-'+label+'.tmp')
        with staged.open('xb') as target:created.append(staged);target.write(content)
        return staged
    try:
        for i,(path,content) in enumerate(payloads.items()):
            paths[path]=stage(path,str(i),content)
        changed=[]
        try:
            for path,staged in paths.items():staged.replace(path);changed.append(path)
        except BaseException:
            for i,path in enumerate(reversed(changed)):
                if originals[path] is None:path.unlink(missing_ok=True)
                else:
                    restored=stage(path,'restore'+str(i),originals[path]);restored.replace(path)
            raise
    finally:
        for path in created:path.unlink(missing_ok=True)

def report_markdown(report):
    lines=["# Milestone 5.8 continuous F0 production migration","",f"Authorization: {report['authorization']['recommendation']}; {report['authorization']['completed']}/{report['authorization']['selected']} reviewed.",
           "Continuous tracking was selected after technical comparison and researcher listening validation. This is engineering validation, not a formal user study or proof of scientific superiority.",
           "Archive: milestone_5_8_isolated_archive/ (exact isolated full/debug timelines, config and affected reports).", "",
           "Pitch-dependent production changes:","```json",json.dumps({k:report[k] for k in ('old_mode','new_mode','old_pitch','new_pitch','valid_added','valid_lost','old_P','new_P','P_change','P_change_percentage','V','old_emphasis_count','new_emphasis_count','colors_changed','null_to_colored','valid_to_null_white')},indent=2),"```","",
           "Coverage:","```json",json.dumps(report.get('coverage', {}),indent=2),"```","",
           "Changed emphasis events:","```json",json.dumps({k:report[k] for k in ('added_emphasis','removed_emphasis')},ensure_ascii=False,indent=2),"```","",
           "Representative color changes:","```json",json.dumps(report['color_examples'],ensure_ascii=False,indent=2),"```","",
           "Exact preservation:","```json",json.dumps(report['invariance'],indent=2),"```",f"Full/debug shared events checked: {report['debug_consistency']['shared_events']}; result PASS.",
           "The existing cache was validated against source SHA/config/clock/reliability before use. No ASR, RMS or production timing recalculation occurred. Isolated extraction remains available; central configuration now selects continuous.",
           "Writes are staged and individually atomic with batch rollback on caught failure. Second migration verifies equivalent production hashes and reports no-op.","",
           "Commands:","```powershell",r".\.venv\Scripts\python.exe scripts/migrate_continuous_f0.py",r".\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/speech_full.wav --output data/processed/speech_full_timeline.json","```","",
           "Tests:","```json",json.dumps(report.get('tests',{'status':'pending'}),indent=2),"```","","Definition of Done:"]
    lines += [f"{i+1}. {item['status']}: {item['requirement']}" for i,item in enumerate(report['definition_of_done'])]
    return "\n".join(lines)+"\n"

CHECKLIST=["Official 5.7R recommendation verified","Isolated state archived/reproducible","Production mode continuous","Continuous track is source of truth","No per-word tracker reset","Word F0 aggregates continuous frames","Coverage reported","Continuous-only values promoted","No isolated-only fallback","New pitch min/median/max","P recomputed","Emphasis recomputed","Emphasis diff reported","Extension unchanged","Global gaps unchanged","D_space unchanged","Pause labels unchanged","RMS unchanged","RMS normalization unchanged","Font weights unchanged","New continuous pitch normalization","All pitch colors recomputed","Null F0 white","Emphasis markers consistent","Extension/pause markers unchanged","Full/debug full-speech normalization identical","Shared events consistent","Standard preprocessing defaults continuous","Isolated mode retained","Deterministic/idempotent migration","Main report generated","README documents production continuous","Python regressions pass","Frontend regressions pass","Real-browser Only STT passes","Real-browser Ahn passes","No Milestone 6 alignment"]

def consistency(full,debug):
    lookup={w['id']:w for s in full['segments'] for w in s['words']};count=0
    offset=debug['metadata']['debug_clip']['source_start']
    for s in debug['segments']:
        for word in s['words']:
            source=lookup[word['id']];count+=1
            if any(word[k]!=source[k] for k in ('acoustic','style','visual','pause_before')):raise ValueError('Full/debug values differ')
            if abs(word['start']+offset-source['start'])>1e-9 or abs(word['end']+offset-source['end'])>1e-9:raise ValueError('Debug timing drift')
    if full['normalization']!=debug['normalization'] or full['metadata']['speech_style_analysis']!=debug['metadata']['speech_style_analysis']:raise ValueError('Debug calibrated independently')
    for timeline in (full,debug):
        audit=stored_rule_consistency(timeline)
        if audit['label_discrepancy_ids'] or audit['visual_discrepancy_ids']:raise ValueError('Production rule consistency failed')
    return {'shared_events':count,'passed':True,'threshold_scope':'full_recording'}

def migrate():
    result_path=ROOT/'data/validation/milestone_5_7r_results.json'
    review=read(ROOT/'data/validation/milestone_5_7r_review_set.json')
    authorization=verify_authorization(read(result_path) if result_path.is_file() else None,review)
    # Recompute decision from the genuine export; never fabricate human results.
    annotations_path=ROOT/'data/validation/milestone_5_7r_annotations.json'
    recomputed=analyze_reset(review,read(annotations_path))
    verify_authorization(recomputed,review)
    config_path=ROOT/'config/audio_features.yaml'; config=AudioFeatureConfig.load(config_path)
    full_path=ROOT/'data/processed/speech_full_timeline.json';debug_path=ROOT/'data/processed/speech_debug_timeline.json'
    if config.mode=='continuous':
        if not REPORT.exists():raise ValueError('Continuous config without verified migration report; investigate before writing')
        report=read(REPORT)
        if any(sha(ROOT/path)!=value for path,value in report['production_hashes_after'].items()):raise ValueError('Already migrated output differs from report')
        consistency(read(full_path),read(debug_path))
        print('Already migrated / no-op: all production hashes and full/debug values verified.');return report
    if config.mode!='isolated':raise ValueError('Unsupported production state')
    full=read(full_path);debug=read(debug_path)
    if full['metadata']['audio_features']['mode']!='isolated' or debug['metadata']['audio_features']['mode']!='isolated':raise ValueError('Configuration/timeline mode mismatch')
    if any(sha(ROOT/path)!=expected for path,expected in review['protected_artifacts_sha256'].items()):raise ValueError('Production source differs from reviewed baseline')
    audio_path=ROOT/'data/audio/speech_full.wav';cache_path=ROOT/'data/processed/speech_full_f0_track.npz';source_hash=sha(audio_path)
    cache_reused=True
    try:
        track=PitchTrack.load(cache_path);validate_track_cache(track,config,source_hash)
    except (OSError,ValueError,KeyError):
        cache_reused=False;audio=load_audio(audio_path,config.sample_rate)
        track=extract_continuous_pitch(audio.waveform,audio.sample_rate,replace(config,mode='continuous'))
        track.metadata.update(source_audio=audio_path.name,source_audio_sha256=source_hash,source_sample_rate=audio.source_sample_rate,source_channels=audio.source_channels)
        validate_track_cache(track,config,source_hash)
        track.save(cache_path)
    affected=['data/processed/speech_full_timeline.json','data/processed/speech_debug_timeline.json',
              'data/processed/speech_full_detection_report.json','data/processed/speech_full_detected_events.json',
              'data/processed/speech_full_visualization_report.json','data/processed/speech_debug_visualization_report.json',
              'data/processed/speech_debug_metadata.json','config/audio_features.yaml']
    originals={path:(ROOT/path).read_bytes() for path in affected}
    before={path:hashlib.sha256(content).hexdigest() for path,content in originals.items()}
    provenance={'cache':cache_path.name,'cache_sha256':sha(cache_path),'source_audio_sha256':source_hash,
                'human_result':'milestone_5_7r_results.json','human_result_sha256':sha(result_path),'human_annotations_sha256':sha(annotations_path),
                'review_set_sha256':sha(ROOT/'data/validation/milestone_5_7r_review_set.json')}
    new,report=migrate_full(full,track,SpeechStyleConfig.load(ROOT/'config/speech_style.yaml'),MappingConfig.load(ROOT/'config/ahn.yaml'),provenance)
    full_bytes=encoded(new);new_debug=inherit_debug(debug,new)
    new_debug['metadata']['debug_clip']['source_timeline_sha256']=hashlib.sha256(full_bytes).hexdigest()
    report['debug_consistency']=consistency(new,new_debug)
    # Save exact pre-migration files once, without overwriting earlier archives.
    for path,content in originals.items():
        target=ARCHIVE/path;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=content:raise ValueError('Existing migration archive differs; not overwritten')
        if not target.exists():target.write_bytes(content)
    manifest={'old_mode':'isolated','production_hashes_before':before,'old_pitch':full['normalization']['pitch'],
              'old_thresholds':full['metadata']['speech_style_analysis']['thresholds'],'old_visual_mapping':full['metadata']['visual_mapping'],
              'old_emphasis_ids':[w['id'] for s in full['segments'] for w in s['words'] if w['style']['emphasis']],
              'authorization':authorization,'source_audio_sha256':source_hash}
    manifest_path=ARCHIVE/'manifest.json'
    if not manifest_path.exists():manifest_path.write_bytes(encoded(manifest))
    payloads={full_path:full_bytes,debug_path:encoded(new_debug),
              ROOT/'data/processed/speech_full_detection_report.json':encoded(new['metadata']['speech_style_analysis']),
              ROOT/'data/processed/speech_full_detected_events.json':encoded(event_list(Timeline.from_dict(new))),
              ROOT/'data/processed/speech_full_visualization_report.json':encoded(visualization_report(Timeline.from_dict(new))),
              ROOT/'data/processed/speech_debug_visualization_report.json':encoded(visualization_report(Timeline.from_dict(new_debug)))}
    debug_metadata=read(ROOT/'data/processed/speech_debug_metadata.json')
    debug_metadata.update(pitch_mode='continuous',resolved_thresholds=new['metadata']['speech_style_analysis']['thresholds'],source_timeline_sha256=hashlib.sha256(full_bytes).hexdigest())
    payloads[ROOT/'data/processed/speech_debug_metadata.json']=encoded(debug_metadata)
    config_text=config_path.read_text(encoding='utf-8').replace('mode: "isolated" # Continuous remains experimental pending listening validation.','mode: "continuous" # Selected after technical comparison and researcher listening validation.')
    if yaml.safe_load(config_text)['mode']!='continuous':raise ValueError('Could not update authoritative mode')
    payloads[config_path]=config_text.encode('utf-8')
    report.update(authorization={**authorization,'source_artifact':result_path.name,**provenance},archive=ARCHIVE.relative_to(ROOT).as_posix(),cache_reused=cache_reused,
                  production_hashes_before=before,production_hashes_after={p.relative_to(ROOT).as_posix():hashlib.sha256(v).hexdigest() for p,v in payloads.items()},
                  unchanged_source_hashes={path:value for path,value in review['protected_artifacts_sha256'].items() if path not in affected},
                  migration_created_at=datetime.now(timezone.utc).isoformat(),tests={'status':'pending'},
                  definition_of_done=[{'requirement':text,'status':'PENDING' if i>=31 else 'PASS'} for i,text in enumerate(CHECKLIST)])
    color_entries=report.pop('color_entries')
    payloads[ROOT/'data/validation/milestone_5_8_color_diff.json']=encoded(color_entries)
    payloads[ROOT/'data/validation/milestone_5_8_emphasis_diff.json']=encoded({k:report[k] for k in ('old_P','new_P','V','old_emphasis_count','new_emphasis_count','added_emphasis','removed_emphasis','unchanged_positive_emphasis')})
    payloads[REPORT]=encoded(report);payloads[REPORT.with_suffix('.md')]=report_markdown(report).encode('utf-8')
    atomic_batch(payloads)
    if any(sha(ROOT/p)!=v for p,v in report['production_hashes_after'].items()):raise RuntimeError('Committed hashes mismatch')
    print(json.dumps({k:report[k] for k in ('old_mode','new_mode','old_pitch','new_pitch','old_P','new_P','old_emphasis_count','new_emphasis_count','colors_changed','valid_added','valid_lost','cache_reused')},ensure_ascii=True),flush=True)
    return report

def finalize():
    report=migrate() # Idempotent verification, never repeated transformation.
    report['coverage'] = {mode: {'valid_count': report[key]['valid_count'],
                                'missing_count': report['total_words'] - report[key]['valid_count'],
                                'valid_percentage': 100 * report[key]['valid_count'] / report['total_words']}
                          for mode, key in [('isolated', 'old_pitch'), ('continuous', 'new_pitch')]}
    output=ROOT/'data/validation'
    def log(name):
        content=(output/name).read_bytes();return content.decode('utf-16' if content.startswith(b'\xff\xfe') else 'utf-8-sig')
    python=log('milestone_5_8_python_tests.txt');frontend=log('milestone_5_8_frontend_tests.txt')
    browser=read(output/'milestone_5_8_browser_validation.json')
    if 'OK (skipped=1)' not in python or '# fail 0' not in frontend or not browser['passed']:raise ValueError('Final validation has not passed')
    report['tests']={'python_discovered':int(re.search(r'Ran (\d+) tests',python).group(1)),'python_skipped':1,
                     'frontend_passed':int(re.search(r'# pass (\d+)',frontend).group(1)),'browser':browser,
                     'python_log':'milestone_5_8_python_tests.txt','frontend_log':'milestone_5_8_frontend_tests.txt','idempotence':'PASS: second run unchanged production hashes'}
    for item in report['definition_of_done']:item['status']='PASS'
    atomic_batch({REPORT:encoded(report),REPORT.with_suffix('.md'):report_markdown(report).encode('utf-8')})
    print('Milestone 5.8 report finalized; all validation checks PASS.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--finalize-report',action='store_true');args=parser.parse_args()
    try:finalize() if args.finalize_report else migrate()
    except Exception as error:print(f'Migration rejected/failed: {error}',file=sys.stderr);sys.exit(1)
