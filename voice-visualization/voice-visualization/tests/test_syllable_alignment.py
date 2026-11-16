from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
import numpy as np
from backend.syllable_alignment import (AlignmentConfig, unitize, text_mapping, ctc_viterbi,
                                       align_timeline, inherit_debug, provenance, cache_valid, assert_invariant)
from backend.alignment_report import alignment_report
from backend.schemas import Timeline

ROOT=Path(__file__).resolve().parents[1]


def fixture(text='중요한'):
    return {'version':'0.1','audio':{'src':'a.wav','duration':2},'normalization':{'pitch':None,'volume':None},
            'metadata':{},'segments':[{'id':'s','text':text,'start':.2,'end':1.2,
             'words':[{'id':'w','text':text,'start':.3,'end':1,'separator':'','units':[]}]}]}


class FakeProvider:
    vocabulary={c:i+1 for i,c in enumerate('중요한가안녕하세본선정말문장을')}
    delimiter='|';metadata={'provider':'synthetic_test_only'}
    def __init__(self, spans=None): self.calls=0;self.spans=spans
    def align(self,audio,targets):
        self.calls+=1
        return self.spans if self.spans is not None else [{'start':.25+i*.16,'end':.34+i*.16,'score':.8} for i in range(len(targets))]


class SyllableTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.audio=Path(self.directory.name)/'a.wav'
        with wave.open(str(self.audio),'wb') as stream:
            stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(bytes(64000))
    def tearDown(self):self.directory.cleanup()
    def align(self, timeline=None, provider=None, **kwargs):
        return align_timeline(timeline or fixture(),self.audio,provider=provider or FakeProvider(),**kwargs)

    def test_hangul_count_reconstruction(self):
        for text in ('가','중요한','안녕하세요'):
            units=unitize({'id':'w','text':text});self.assertEqual(''.join(u['text'] for u in units),text)
            self.assertEqual(len(units),len(text));self.assertTrue(all(u['unit_type']=='hangul_syllable' for u in units))

    def test_punctuation_no_speech_timing(self):
        for text in ('안녕하세요?','정말!','본선,'):
            units=unitize({'id':'w','text':text});self.assertEqual(units[-1]['unit_type'],'punctuation')
            self.assertIsNone(units[-1]['start']);self.assertFalse(units[-1]['alignable'])

    def test_mixed_policy(self):
        for text,count in [('AI가',1),('400문장을',3),('GPT-5',0)]:
            units=unitize({'id':'w','text':text});self.assertEqual(sum(u['alignable'] for u in units),count)
            self.assertEqual(''.join(u['text'] for u in units),text)

    def test_positions_and_jamo_mapping(self):
        import unicodedata
        segment=fixture('한?')['segments'][0];segment['words'][0]['units']=unitize(segment['words'][0])
        vocabulary={c:i for i,c in enumerate(unicodedata.normalize('NFD','한'))}
        targets,mapping=text_mapping(segment,vocabulary)
        self.assertEqual(len(targets),3);self.assertEqual(mapping[0]['token_positions'],[0,1,2])
        self.assertEqual(mapping[1]['token_positions'],[]);self.assertEqual(''.join(r['text'] for r in mapping),'한?')

    def test_space_mapping(self):
        segment={'text':'가 한?', 'words':[{'id':'a','text':'가','separator':'','units':unitize({'id':'a','text':'가'})},
                    {'id':'b','text':'한?','separator':' ','units':unitize({'id':'b','text':'한?'})}]}
        targets,mapping=text_mapping(segment,{'가':1,'한':2,'|':3})
        self.assertEqual(targets,[1,3,2]);self.assertIsNone(mapping[1]['word_id'])
        self.assertEqual(mapping[2]['canonical_segment_position'],2)
        segment=fixture('가 한')['segments'][0];segment['words'][0]['units']=unitize(segment['words'][0])
        targets,mapping=text_mapping(segment,{'가':1,'한':2,'|':3})
        self.assertEqual(targets,[1,3,2]);self.assertEqual(mapping[1]['token_positions'],[1])
        self.assertFalse(segment['words'][0]['units'][1]['alignable'])

    def test_ctc_repeated_targets_and_blank_gaps(self):
        probabilities=np.array([[.01,.99],[.99,.01],[.01,.99]])
        result=ctc_viterbi(np.log(probabilities),[1,1],0)
        self.assertEqual([r['first_frame'] for r in result],[0,2]);self.assertEqual(result[0]['last_frame'],1)
        self.assertEqual(result[0]['blank_path_frame_count'],1)
        self.assertEqual(result[0]['label_last_frame'],0)
        with self.assertRaises(ValueError):ctc_viterbi(np.log(probabilities[:1]),[1,1],0)

    def test_ctc_acoustic_path_extents_exclude_window_padding(self):
        probabilities=np.array([[.99,.005,.005],[.005,.99,.005],[.99,.005,.005],
                                [.005,.005,.99],[.99,.005,.005]])
        result=ctc_viterbi(np.log(probabilities),[1,2],0)
        self.assertEqual([(r['first_frame'],r['last_frame']) for r in result],[(1,2),(3,3)])
        self.assertAlmostEqual(result[0]['score'],.99)
        self.assertEqual(result[0]['label_first_frame'],1)

    def test_mapping_measured_unequal_intervals_and_invariance(self):
        spans=[{'start':.25,'end':.29,'score':.8},{'start':.31,'end':.5,'score':.7},{'start':.55,'end':.75,'score':.9}]
        before=fixture();after,cache=self.align(before,FakeProvider(spans));assert_invariant(before,after)
        units=after['segments'][0]['words'][0]['units'];self.assertEqual([u['text'] for u in units],list('중요한'))
        self.assertAlmostEqual(units[0]['start'],.3);self.assertAlmostEqual(units[1]['start'],.36)
        self.assertAlmostEqual(units[0]['end']-units[0]['start'],.04);Timeline.from_dict(after)
        self.assertEqual(cache['mappings'][0]['window_start'],.05)

    def test_failed_unit_null_no_interpolation(self):
        provider=FakeProvider();provider.vocabulary={'중':1,'한':2}
        after,_=self.align(provider=provider);units=after['segments'][0]['words'][0]['units']
        self.assertEqual(units[1]['alignment']['status'],'unaligned');self.assertIsNone(units[1]['start'])
        self.assertIsNone(units[1]['end']);self.assertEqual(units[1]['alignment']['reason'],'unsupported_dictionary')

    def test_malformed_monotonicity_rejected(self):
        spans=[{'start':.3,'end':.6,'score':.8},{'start':.2,'end':.4,'score':.8},{'start':.7,'end':.8,'score':.8}]
        after,_=self.align(provider=FakeProvider(spans));u=after['segments'][0]['words'][0]['units'][1]
        self.assertEqual(u['alignment']['reason'],'non_monotonic_or_overlap');self.assertIsNone(u['start'])

    def test_bounds_exact_tolerance_far(self):
        spans=[{'start':.2,'end':.3,'score':.8},{'start':.4,'end':.5,'score':.8},{'start':1.3,'end':1.4,'score':.8}]
        after,_=self.align(provider=FakeProvider(spans));report,_,_=alignment_report(after)
        self.assertEqual(report['timing_quality']['outside_word_exact'],1)
        self.assertEqual(report['timing_quality']['outside_word_tolerance'],0)
        self.assertEqual(report['timing_quality']['rejected_candidate_outside_word_tolerance'],1)

    def test_provider_failure_and_zero_duration(self):
        with patch.object(FakeProvider,'align',side_effect=RuntimeError('test failure')):
            after,_=self.align();self.assertTrue(all(u['start'] is None for u in after['segments'][0]['words'][0]['units']))
        spans=[{'start':.3,'end':.3,'score':.8}]*3
        after,_=self.align(provider=FakeProvider(spans));report,_,_=alignment_report(after)
        self.assertEqual(report['timing_quality']['rejected_candidate_zero_duration'],3)

    def test_full_debug_rebase_null_and_diagnostics(self):
        full,_=self.align();debug=fixture();debug['audio']['duration']=1.8;debug['metadata']['debug_clip']={'source_start':.2}
        for segment in debug['segments']:
            segment['start']-=.2;segment['end']-=.2
            for word in segment['words']:word['start']-=.2;word['end']-=.2
        rebased=inherit_debug(full,debug)
        for source,unit in zip(full['segments'][0]['words'][0]['units'],rebased['segments'][0]['words'][0]['units']):
            self.assertAlmostEqual(source['start']-.2,unit['start']);self.assertEqual(source['alignment'],unit['alignment'])
        with self.assertRaises(ValueError):self.align(debug)

    def test_cache_reuse_and_invalidation(self):
        original=fixture();after,cache=self.align(original);path=Path(self.directory.name)/'cache.json';path.write_text(json.dumps(cache),encoding='utf-8')
        with patch('backend.syllable_alignment.KoreanCTCProvider',side_effect=AssertionError('cache should not load model')):
            restored,_=align_timeline(original,self.audio,cache_path=path)
            self.assertEqual(after['segments'],restored['segments'])
        identity=provenance(self.audio,original,AlignmentConfig());self.assertTrue(cache_valid(cache,identity))
        for key in ('audio_sha256','canonical_timeline_sha256','model','revision','config_sha256'):
            changed=deepcopy(identity);changed[key]='changed';self.assertFalse(cache_valid(cache,changed))
        changed=deepcopy(cache);changed['segments'][0]['words'][0]['units'][0]['text']='wrong'
        self.assertFalse(cache_valid(changed,identity))

    def test_new_units_cannot_contain_acoustic_fields(self):
        after,_=self.align();after['segments'][0]['words'][0]['units'][0]['pitch']=100
        with self.assertRaises(ValueError):Timeline.from_dict(after)

    def test_standard_cli_alignment_default_and_explicit_download(self):
        from scripts.preprocess_audio import main
        with patch('sys.argv',['preprocess_audio.py','--input','unused.wav','--output','unused.json']), patch('scripts.preprocess_audio.preprocess_audio') as run:
            self.assertEqual(main(),0)
            self.assertTrue(run.call_args.kwargs['alignment_config'].enabled)
            self.assertFalse(run.call_args.kwargs['allow_alignment_model_download'])

    def test_standard_cli_recovery_skip(self):
        from scripts.preprocess_audio import main
        with patch('sys.argv',['preprocess_audio.py','--input','unused.wav','--output','unused.json','--skip-syllable-alignment']), patch('scripts.preprocess_audio.preprocess_audio') as run:
            self.assertEqual(main(),0)
            self.assertIsNone(run.call_args.kwargs['alignment_config'])
            self.assertTrue(run.call_args.kwargs['skip_syllable_alignment'])

    @unittest.skipUnless(os.environ.get('VOVI_REAL_ALIGNMENT')=='1','Explicit real-model opt-in only; normal tests download nothing')
    def test_real_model_opt_in(self):
        timeline=json.loads((ROOT/'data/processed/speech_full_timeline.json').read_text(encoding='utf-8'))
        aligned,cache=align_timeline(timeline,ROOT/'data/audio/speech_full.wav',cache_path=ROOT/'data/processed/speech_full_syllable_alignment.json')
        self.assertGreater(sum(u['alignment']['status']=='aligned' for s in aligned['segments'] for w in s['words'] for u in w['units']),0)
