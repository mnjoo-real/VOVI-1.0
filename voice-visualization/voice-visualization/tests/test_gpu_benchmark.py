import unittest
from scripts.benchmark_gpu_pipeline import event_latency_summary,queue_step,statistics
from backend.live import LiveConfig

class GPUQueueTests(unittest.TestCase):
    def test_worker_accumulates_lag_when_inference_is_slower_than_input(self):
        available=0
        waits=[]
        for arrival in (.5,1.,1.5):
            result=queue_step(arrival,1.,available,5.)
            available=result['finish']; waits.append(result['wait'])
        self.assertEqual(waits,[0.,.5,1.])
        self.assertEqual(available,3.5)
    def test_future_silence_clears_queue_and_end_of_source_caps_audio_backlog(self):
        self.assertEqual(queue_step(5.,.2,2.,10.)['wait'],0.)
        self.assertEqual(queue_step(10.,20.,9.,10.)['queued_audio_seconds'],0.)
        self.assertEqual(statistics([])['median'],None)
    def test_device_overrides_do_not_change_offline_configs(self):
        config=LiveConfig(stt_device='cuda',stt_compute_type='float16',alignment_device='cuda')
        self.assertEqual(config.stt_device,'cuda')
        with self.assertRaises(ValueError): LiveConfig(stt_device='t4')

    def test_final_latency_uses_last_caption_word_not_endpoint_only(self):
        event=dict(end=4.0,words=[dict(end=2.8),dict(end=3.3)])
        result=event_latency_summary(event,5.2)
        self.assertAlmostEqual(result['response_after_event_end_seconds'],1.2)
        self.assertAlmostEqual(result['response_after_last_word_seconds'],1.9)

if __name__=='__main__': unittest.main()
