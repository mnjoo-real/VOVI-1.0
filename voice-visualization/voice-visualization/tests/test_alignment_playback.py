from copy import deepcopy
import unittest
from backend.alignment_playback import local_time, validate_review
from scripts.prepare_alignment_validation import ROOT, OUT, read, verify_production


class PlaybackIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review=read(OUT/'milestone_6_5r_review_set.json')
        cls.timeline=read(ROOT/'data/processed/speech_full_timeline.json')

    def test_all_50_source_samples_and_structural_mappings(self):
        result=validate_review(self.review,self.timeline,ROOT)
        self.assertEqual(result['checked'],50);self.assertEqual(result['status'],'PASS')

    def test_first_event_and_selection_unchanged(self):
        old=read(OUT/'milestone_6_5_review_set.json')
        self.assertEqual([s['word_id'] for s in old['samples']],[s['canonical_id'] for s in self.review['samples']])
        event=self.review['samples'][0]
        self.assertEqual(event['canonical_id'],'word_0160_0001');self.assertEqual((event['start'],event['end']),(440.76,441.36))
        self.assertEqual(event['text'],old['samples'][0]['text'])

    def test_single_rebase_only(self):
        self.assertEqual(local_time(440.76,440.16),440.76-440.16)
        bad=deepcopy(self.review);bad['samples'][0]['word_local_start']-=bad['samples'][0]['audio']['source_start_abs']
        with self.assertRaisesRegex(ValueError,'rebasing'):validate_review(bad,self.timeline,ROOT,check_audio=False)

    def test_wrong_text_word_id_and_timestamp_fail(self):
        for key,value in [('canonical_id','missing'),('text','wrong'),('start',1.0)]:
            bad=deepcopy(self.review);bad['samples'][0][key]=value
            with self.assertRaises(ValueError):validate_review(bad,self.timeline,ROOT,check_audio=False)

    def test_context_must_contain_target(self):
        bad=deepcopy(self.review);bad['samples'][0]['context_start']=bad['samples'][0]['start']+.1
        with self.assertRaisesRegex(ValueError,'contain target'):validate_review(bad,self.timeline,ROOT,check_audio=False)

    def test_rejected_candidate_not_replaced_by_word_timing(self):
        bad=deepcopy(self.review)
        sample=next(s for s in bad['samples'] if any(u['alignment_status']=='unaligned' and u['candidate_start'] is not None for u in s['units']))
        unit=next(u for u in sample['units'] if u['alignment_status']=='unaligned' and u['candidate_start'] is not None)
        unit['candidate_start']=sample['start']
        with self.assertRaisesRegex(ValueError,'interval mismatch'):validate_review(bad,self.timeline,ROOT,check_audio=False)

    def test_wrong_audio_and_coordinate_metadata_fail(self):
        for field,value in [('coordinate_system','debug_relative'),('src','../data/audio/speech_full.wav')]:
            bad=deepcopy(self.review);bad['samples'][0]['audio'][field]=value
            with self.assertRaises(ValueError):validate_review(bad,self.timeline,ROOT,check_audio=False)

    def test_old_review_version_rejected(self):
        with self.assertRaisesRegex(ValueError,'Superseded'):validate_review(read(OUT/'milestone_6_5_review_set.json'),self.timeline,ROOT,check_audio=False)

    def test_production_and_preserved_old_review_hashes(self):
        from backend.syllable_alignment import file_hash
        verify_production(read(OUT/'milestone_6_5_baseline_manifest.json'))
        for path,sha in read(OUT/'milestone_6_5_superseded.json')['preserved_files'].items():self.assertEqual(file_hash(ROOT/path),sha)

    def test_native_pcm_auditor_rejects_wrong_source_position(self):
        import numpy as np
        from scripts.check_alignment_playback_browser import native_source_position
        sr=44100;signal=np.random.default_rng(65).normal(0,.1,(sr*3,2)).astype('float32')
        wrong=signal[int(.8*sr):int(2*sr)].mean(axis=1)
        self.assertFalse(native_source_position(wrong,signal,sr,0)['passed'])

    def test_native_pcm_auditor_handles_startup_drain_without_false_failure(self):
        import numpy as np
        from scripts.check_alignment_playback_browser import native_source_position
        sr=44100;signal=np.random.default_rng(65).normal(0,.1,(sr*3,2)).astype('float32')
        actual=np.concatenate((np.zeros(int(.04*sr)),signal[:int(1.2*sr)].mean(axis=1)))
        self.assertTrue(native_source_position(actual,signal,sr,0)['passed'])

    def test_pcm_encoding_is_deterministic_and_sample_exact(self):
        import io
        import numpy as np
        import soundfile as sf
        from scripts.prepare_alignment_playback_fix import pcm_wav_bytes
        samples=np.array([[.1,-.2],[.3,-.4]],dtype='float32')
        encoded=pcm_wav_bytes(samples,44100)
        self.assertEqual(encoded,pcm_wav_bytes(samples,44100));self.assertTrue(encoded.startswith(b'RIFF'))
        decoded,sr=sf.read(io.BytesIO(encoded),dtype='float32',always_2d=True)
        self.assertEqual(sr,44100);self.assertTrue(np.array_equal(decoded,samples))

    def test_superseded_preparation_and_certification_fail_closed(self):
        from scripts.prepare_alignment_validation import main as prepare_old
        from scripts.finalize_alignment_validation import main as certify_old
        for operation in (prepare_old,certify_old):
            with self.assertRaisesRegex(ValueError,'[Ss]uperseded'):operation()
