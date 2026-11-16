from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from backend.asr import ASRResult,ASRSegment,ASRWord,STTConfig
from backend.preprocess import build_timeline,preprocess_audio
from backend.schemas import AcousticFeatures,Timeline
from backend.audio_features import AudioFeatureConfig,AudioData,recording_statistics
from backend.continuous_pitch import PitchTrack,aggregate_pitch,validate_track_cache
from backend.speech_style import SpeechStyleConfig,apply_speech_styles
from backend.ahn_mapping import MappingConfig,apply_visual_mapping,pitch_to_color
from backend.f0_migration import migrate_full,verify_authorization,assert_pitch_only
from scripts.migrate_continuous_f0 import atomic_batch,consistency

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))

class MigrationTests(unittest.TestCase):
    def fixture(self):
        tokens=[chr(0xac00+i) for i in range(5)]
        sources=[ASRWord(text,i*.5,i*.5+.4) for i,text in enumerate(tokens)]
        timeline=build_timeline(ASRResult('ko',1,3,[ASRSegment(' '.join(tokens),0,2.4,sources)]),'../audio/speech_full.wav',STTConfig(),'speech_full.wav')
        words=timeline.segments[0].words
        for word,f0,rms in zip(words,[100,200,300,400,500],[.01,.1,.2,.3,.5]):word.acoustic=AcousticFeatures(rms,f0,1,1,1,'voiced')
        timeline.normalization=recording_statistics(words,AudioFeatureConfig())
        timeline.metadata['audio_features']={'mode':'isolated','fmin_hz':65,'fmax_hz':600}
        style=SpeechStyleConfig.load(ROOT/'config/speech_style.yaml');mapping=MappingConfig.load(ROOT/'config/ahn.yaml')
        apply_speech_styles(timeline,style);apply_visual_mapping(timeline,config=mapping)
        track=PitchTrack(np.array([.2,.7,1.2,1.7,2.2]),np.array([100,200,300,450,150.]),np.ones(5),np.ones(5,dtype=bool),np.ones(5),
                         {'timestamp_convention':'center','aggregation':'[start,end)','reliability':'synthetic reliable mask'})
        return asdict(timeline),track,style,mapping

    def test_authorization_success_failure_missing_and_completion(self):
        review=read('data/validation/milestone_5_7r_review_set.json')
        result=read('data/validation/milestone_5_7r_results.json');verify_authorization(result,review)
        for recommendation in ('KEEP_ISOLATED','MORE_VALIDATION_REQUIRED'):
            with self.assertRaises(ValueError):verify_authorization({**result,'recommendation':recommendation},review)
        with self.assertRaises(ValueError):verify_authorization(None,review)
        with self.assertRaises(ValueError):verify_authorization({**result,'completed':1,'completion_percentage':100/56},review)

    def test_threshold_emphasis_colors_and_unrelated_fields(self):
        old,track,style,mapping=self.fixture();before=deepcopy(old)
        new,report=migrate_full(old,track,style,mapping,{'cache_sha256':'synthetic'})
        self.assertEqual(old,before);self.assertNotEqual(report['old_P'],report['new_P'])
        last_old=old['segments'][0]['words'][-1];last_new=new['segments'][0]['words'][-1]
        self.assertTrue(last_old['style']['emphasis']);self.assertFalse(last_new['style']['emphasis'])
        self.assertIsNone(last_new['visual']['emphasis_marker']);assert_pitch_only(old,new)
        p=new['normalization']['pitch']
        self.assertEqual(pitch_to_color(p['min'],p['min'],p['median'],p['max']),mapping.low_color)
        self.assertEqual(pitch_to_color(p['median'],p['min'],p['median'],p['max']),mapping.neutral_color)
        self.assertEqual(pitch_to_color(p['max'],p['min'],p['median'],p['max']),mapping.high_color)
        again,_=migrate_full(old,track,style,mapping,{'cache_sha256':'synthetic'});self.assertEqual(new,again)
        broken=deepcopy(new);broken['segments'][0]['words'][0]['acoustic']['rms']=.9
        with self.assertRaises(ValueError):assert_pitch_only(old,broken)

    def test_no_legacy_fallback_and_continuous_only_promotion(self):
        old,track,style,mapping=self.fixture()
        track.voiced[-1]=False;track.f0_hz[-1]=np.nan
        new,_=migrate_full(old,track,style,mapping,{'cache_sha256':'synthetic'})
        last=new['segments'][0]['words'][-1]
        self.assertIsNone(last['acoustic']['f0_hz']);self.assertEqual(last['visual']['color'],'#FFFFFF')
        old['segments'][0]['words'][0]['acoustic']=asdict(AcousticFeatures(.01,None,0,1,0,'unvoiced'))
        new,_=migrate_full(old,track,style,mapping,{'cache_sha256':'synthetic'})
        first=new['segments'][0]['words'][0]
        self.assertEqual(first['acoustic']['f0_hz'],100);self.assertEqual(first['visual']['color'],mapping.low_color)

    def test_real_production_matches_track_and_debug_and_archive(self):
        full=read('data/processed/speech_full_timeline.json');debug=read('data/processed/speech_debug_timeline.json')
        old=read('data/validation/milestone_5_8_isolated_archive/data/processed/speech_full_timeline.json')
        track=PitchTrack.load(ROOT/'data/processed/speech_full_f0_track.npz')
        # Later alignment is additive; still verify every pre-existing pitch/non-pitch field.
        from backend.syllable_alignment import base_timeline
        self.assertEqual(full['metadata']['production_pitch_mode'],'continuous');assert_pitch_only(old,base_timeline(full))
        self.assertTrue(consistency(full,debug)['passed'])
        for segment in full['segments']:
            for word in segment['words']:
                if word['timing_source']=='segment_fallback':continue
                result=aggregate_pitch(track,word['start'],word['end'])
                for key in ('f0_hz','voiced_fraction','frame_count','voiced_frame_count','status'):self.assertEqual(word['acoustic'][key],getattr(result,key))
        self.assertEqual(sum(w['acoustic']['f0_hz'] is not None for s in full['segments'] for w in s['words']),835)

    def test_cache_checks_source_settings_clock_and_reliability(self):
        track=PitchTrack.load(ROOT/'data/processed/speech_full_f0_track.npz');config=AudioFeatureConfig.load(ROOT/'config/audio_features.yaml')
        validate_track_cache(track,config,track.metadata['source_audio_sha256'])
        with self.assertRaises(ValueError):validate_track_cache(track,config,'wrong source')
        broken=deepcopy(track);broken.timestamps[0]+=.001
        with self.assertRaises(ValueError):validate_track_cache(broken,config,track.metadata['source_audio_sha256'])
        broken=deepcopy(track);broken.metadata['hop_size']+=1
        with self.assertRaises(ValueError):validate_track_cache(broken,config,track.metadata['source_audio_sha256'])
        broken=deepcopy(track);i=np.where(broken.voiced)[0][0];broken.probabilities[i]=0
        with self.assertRaises(ValueError):validate_track_cache(broken,config,track.metadata['source_audio_sha256'])

    def test_atomic_batch_rolls_back_on_commit_failure(self):
        with TemporaryDirectory(dir=ROOT/'data/validation') as temp:
            a=Path(temp)/'a';b=Path(temp)/'b';a.write_bytes(b'old a');b.write_bytes(b'old b')
            real=Path.replace;failed=False
            def fail_once(path,target):
                nonlocal failed
                if target==b and not failed:failed=True;raise OSError('synthetic commit failure')
                return real(path,target)
            with patch.object(Path,'replace',fail_once),self.assertRaises(OSError):atomic_batch({a:b'new a',b:b'new b'})
            self.assertEqual(a.read_bytes(),b'old a');self.assertEqual(b.read_bytes(),b'old b')

    def test_future_preprocess_default_runs_one_continuous_tracker(self):
        config=AudioFeatureConfig.load(ROOT/'config/audio_features.yaml');self.assertEqual(config.mode,'continuous')
        result=ASRResult('ko',1,1,[ASRSegment('one two',0,1,[ASRWord('one',0,.4),ASRWord('two',.5,1)])])
        samples=(.1*np.sin(2*np.pi*220*np.arange(16000)/16000)).astype(np.float32)
        audio=AudioData(samples,16000,16000,1)
        import librosa
        with TemporaryDirectory() as directory:
            source=Path(directory)/'test.wav';source.touch();output=Path(directory)/'timeline.json'
            with patch('backend.preprocess.transcribe_audio',return_value=result) as asr,patch('backend.audio_features.load_audio',return_value=audio),patch('librosa.pyin',wraps=librosa.pyin) as estimator:
                timeline=preprocess_audio(source,output)
            self.assertEqual(asr.call_count,1);self.assertEqual(estimator.call_count,1)
            self.assertEqual(timeline.metadata['production_pitch_mode'],'continuous')

if __name__=='__main__':unittest.main()
