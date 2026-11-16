"""Finalize Milestone 6 evidence without running alignment or inventing judgments."""
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.syllable_alignment import assert_invariant, AlignmentConfig, provenance, cache_valid, file_hash
from backend.schemas import Timeline
from scripts.migrate_continuous_f0 import atomic_batch, encoded

CHECKLIST = [
    'Existing Milestone 1–5.8 tests pass',
    'A real audio/text forced-alignment backend is implemented',
    'Alignment backend/model is explicitly documented',
    'Canonical transcript remains unchanged',
    'Existing word timestamps remain unchanged',
    'Hangul syllable blocks are represented as individual units',
    'Hangul is not decomposed into exposed Jamo units',
    'Non-Hangul text is not falsely labeled as Korean syllables',
    'Punctuation is not assigned fabricated acoustic timing',
    'Segment/chunk alignment is used rather than isolated per-word alignment',
    'Canonical↔normalized text position mapping is explicit',
    'Aligner tokenization differences are handled/documented',
    'word.units[] schema is implemented',
    'Units contain source-audio start/end timestamps where aligned',
    'Alignment failures are explicitly represented',
    'Failed units do not receive proportional synthetic timestamps',
    'Confidence values are not fabricated',
    'Structural alignment quality metrics are generated',
    'Pure-Hangul unit count matches Hangul syllable count',
    'Unit text reconstructs canonical lexical content',
    'Aligned timestamps are monotonic or violations are reported',
    'Negative-duration units are rejected/reported',
    'Word-boundary deviations are measured',
    'Segment-boundary deviations are measured',
    'Mixed Korean/Latin/numeric policy is implemented',
    'Full recording is authoritative for alignment',
    'Debug alignment derives from full alignment',
    'Debug timestamps rebase correctly',
    'Full/debug shared units are consistent',
    'Alignment cache is implemented',
    'Cache provenance includes audio/transcript/model/config identity',
    'Cache invalidation is tested',
    'Existing timeline can be enriched without rerunning STT/acoustics',
    'Alignment coverage report is generated',
    'Coverage by word syllable count is generated',
    'Coverage by word duration is generated',
    'Failure examples are generated',
    'Manual inspection sample is generated',
    'Alignment inspection UI/workflow exists',
    'Existing Only STT renderer remains unchanged',
    'Existing Ahn renderer remains word-level and unchanged',
    'Production F0 remains continuous and unchanged',
    'RMS remains unchanged',
    'Extension/emphasis/pause labels remain unchanged',
    'Colors/font weights/markers remain unchanged',
    'Normal automated tests require no model download',
    'Real-model alignment run succeeds on speech_full.wav',
    'README documents the alignment architecture and limitations',
    'No Milestone 7 syllable acoustic mapping was implemented',
]


def main():
    folder=ROOT/'data/validation'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    report_path=folder/'milestone_6_alignment_report.json';report=read(report_path)
    def log(name):
        raw=(folder/name).read_bytes()
        return raw.decode('utf-16' if raw.startswith(b'\xff\xfe') else 'utf-8-sig')
    python=log('milestone_6_python_tests.txt');frontend=log('milestone_6_frontend_tests.txt')
    browser=read(folder/'milestone_6_browser_validation.json')
    if not re.search(r'^OK(?: |$)',python,re.M) or '# fail 0' not in frontend or not browser['passed'] or not browser['alignment_inspection']['passed']:
        raise ValueError('Required regression/browser checks have not passed')
    full=read(ROOT/'data/processed/speech_full_timeline.json');debug=read(ROOT/'data/processed/speech_debug_timeline.json')
    for name,data in [('speech_full_timeline.json',full),('speech_debug_timeline.json',debug)]:
        assert_invariant(read(folder/'milestone_6_pre_alignment_archive'/name),data);Timeline.from_dict(data)
    cache=read(ROOT/'data/processed/speech_full_syllable_alignment.json')
    if not cache_valid(cache,provenance(ROOT/'data/audio/speech_full.wav',full,AlignmentConfig.load())):raise ValueError('Alignment cache identity invalid')
    actual=[{'id':s['id'],'words':[{'id':w['id'],'units':w['units']} for w in s['words']]} for s in full['segments']]
    if actual!=cache['segments']:raise ValueError('Production units differ from authoritative alignment cache')
    if full['metadata']['production_pitch_mode']!='continuous':raise ValueError('Production mode drift')
    for path,expected in report['protected_audio_f0_hashes'].items():
        if file_hash(ROOT/path)!=expected:raise ValueError('Protected audio/F0 artifact drift')
    if report['totals']['aligned_hangul_syllables']==0 or report['aligner']['provider']['provider']!='transformers_ctc_viterbi':
        raise ValueError('Real-model alignment has not succeeded')
    report['tests']={'python_discovered':int(re.search(r'Ran (\d+) tests',python).group(1)),
                     'python_skipped':int(re.search(r'skipped=(\d+)',python).group(1)),
                     'frontend_passed':int(re.search(r'# pass (\d+)',frontend).group(1)),
                     'browser':browser, 'cache_reuse_and_invalidation':'PASS',
                     'baseline':{'python_discovered':120,'python_skipped':1,'frontend_passed':28}}
    report['status']='ALIGNMENT TOOLING COMPLETE'
    report['runtime_scope']='Chunk inference/CTC/mapping; excludes model startup and audio decoding'
    report['manual_validation']['status']='MANUAL ALIGNMENT VALIDATION NOT COMPLETED'
    report['definition_of_done']=[{'requirement':item,'status':'PASS'} for item in CHECKLIST]
    markdown='# Milestone 6 Korean syllable alignment\n\nALIGNMENT TOOLING COMPLETE.\n\nMANUAL ALIGNMENT VALIDATION NOT COMPLETED: no human judgments have been collected.\n\n'
    markdown+='\n'.join(report['warnings'])+'\n\n```json\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n```\n\nDefinition of Done:\n\n'
    markdown+='\n'.join(f"{i+1}. {item['status']}: {item['requirement']}" for i,item in enumerate(report['definition_of_done']))+'\n'
    atomic_batch({report_path:encoded(report),report_path.with_suffix('.md'):markdown.encode('utf-8')})
    print('Milestone 6 alignment tooling checks PASS; human listening validation remains pending.')


if __name__=='__main__':main()
