"""GPU microphone prototype through Colab's authenticated kernel-port iframe."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origin', required=True)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    from scripts.serve_live import LiveServer
    from backend.live import LiveConfig, Models
    from backend.emotion import EmotionConfig
    import torch
    import ctranslate2
    if not torch.cuda.is_available() or ctranslate2.get_cuda_device_count() < 1:
        raise RuntimeError('Both PyTorch and CTranslate2 require CUDA; select a Colab GPU runtime')
    config = replace(LiveConfig.load(), emotion_enabled=True, stt_device='cuda',
                     stt_compute_type='float16', alignment_device='cuda')
    server = LiveServer(('127.0.0.1', args.port), config, trusted_origin=args.origin)
    try:
        print('Loading STT, alignment and trained SER on GPU...', flush=True)
        models = Models(config)
        models.prepare_emotion(replace(EmotionConfig.load(), device='cuda', profile_stages=True))
        if models.provider is None or models.emotion is None:
            raise RuntimeError(str(models.alignment_error or models.emotion_error))
        devices = dict(stt=models.stt.device,
            alignment=str(next(models.provider.model.parameters()).device),
            ser=str(next(models.emotion.encoder.parameters()).device),
            head=str(next(models.emotion.head.parameters()).device))
        if not all(device.startswith('cuda') for device in devices.values()):
            raise RuntimeError('GPU device check failed: ' + str(devices))
        server.models = models
        print('READY ' + json.dumps(devices), flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
