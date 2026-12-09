"""Measure peak GPU memory and latency of one 32-frame inference window.

Example:
    python benchmark_vram.py --encoder vitl --input_size 518 1078 --aspect 1.7778
"""
import argparse
import os
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch

from video_depth_anything.video_depth import VideoDepthAnything, INFER_LEN

MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}


def window_shape(input_size, aspect):
    # mirrors Resize(keep_aspect_ratio=True, resize_method='lower_bound', ensure_multiple_of=14)
    h = round(input_size / 14) * 14
    w = max(round(input_size * aspect / 14) * 14, h)
    return h, w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', default='vitl', choices=list(MODEL_CONFIGS))
    parser.add_argument('--input_size', type=int, nargs='+', default=[518, 1078])
    parser.add_argument('--aspect', type=float, default=16 / 9)
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--weights', action='store_true', help='load real checkpoint (default: random init)')
    parser.add_argument('--repeat', type=int, default=2)
    args = parser.parse_args()

    model = VideoDepthAnything(**MODEL_CONFIGS[args.encoder])
    if args.weights:
        model.load_state_dict(torch.load(f'./checkpoints/video_depth_anything_{args.encoder}.pth', map_location='cpu'))
    model = model.cuda().eval()
    torch.cuda.synchronize()
    weights_mb = torch.cuda.memory_allocated() / 2**20

    for size in args.input_size:
        h, w = window_shape(size, args.aspect)
        x = torch.randn(1, INFER_LEN, 3, h, w, device='cuda')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for _ in range(args.repeat):
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.inference_mode(), torch.autocast('cuda', enabled=not args.fp32):
                    out = model(x)
                torch.cuda.synchronize()
                times.append(time.time() - t0)
                del out
            peak = torch.cuda.max_memory_allocated() / 2**30
            reserved = torch.cuda.max_memory_reserved() / 2**30
            print(f'{args.encoder} {h}x{w}: peak alloc {peak:.2f} GiB, peak reserved {reserved:.2f} GiB, '
                  f'{min(times):.2f}s / window  (weights {weights_mb:.0f} MiB)', flush=True)
        except torch.OutOfMemoryError:
            print(f'{args.encoder} {h}x{w}: OOM', flush=True)
        del x


if __name__ == '__main__':
    main()
