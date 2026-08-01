"""Benchmark pure Driver2Map model inference throughput.

Example:
CUDA_VISIBLE_DEVICES=1 python evaluate_fps.py \
    --modelf [xxxxxxx.pt] \
    --instance_seg --direction_pred --fusion_mode seg-masked-atten \
    --align_fusion --dataroot ./dataset --version v1.0-trainval \
    --hdmap_finetune --warmup 50 --iterations 250

Only model forward execution is timed. Dataset loading, host-to-device copies,
metric computation, and model loading are excluded.
"""

import argparse
import statistics

import torch
import tqdm

from data.const import NUM_CLASSES
from data.dataset import semantic_dataset
from model import get_model


def move_model_inputs_to_cuda(batch):
    """Move only the tensors consumed by model.forward to the current GPU."""
    (
        imgs,
        trans,
        rots,
        intrins,
        post_trans,
        post_rots,
        lidar_data,
        lidar_mask,
        car_trans,
        yaw_pitch_roll,
        _semantic_gt,
        _instance_gt,
        _direction_gt,
        prior_map,
        sd_map,
    ) = batch

    return tuple(
        tensor.cuda(non_blocking=True)
        for tensor in (
            imgs,
            trans,
            rots,
            intrins,
            post_trans,
            post_rots,
            lidar_data,
            lidar_mask,
            car_trans,
            yaw_pitch_roll,
            prior_map,
            sd_map,
        )
    )


def benchmark_fps(model, val_loader, warmup, iterations, use_sd_map=True):
    model.eval()
    samples_per_iteration = []
    elapsed_seconds = []
    measured = 0

    with torch.inference_mode():
        progress = tqdm.tqdm(val_loader, desc="Benchmarking")
        for batch_index, batch in enumerate(progress):
            model_inputs = move_model_inputs_to_cuda(batch)
            batch_size = model_inputs[0].shape[0]

            if batch_index < warmup:
                model(*model_inputs, use_sd_map=use_sd_map)
                continue

            if measured >= iterations:
                break

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(*model_inputs, use_sd_map=use_sd_map)
            end.record()
            end.synchronize()

            seconds = start.elapsed_time(end) / 1000.0
            if seconds > 0:
                elapsed_seconds.append(seconds)
                samples_per_iteration.append(batch_size)
                measured += 1
                progress.set_postfix(fps=f"{batch_size / seconds:.2f}")

    if not elapsed_seconds:
        raise RuntimeError(
            "No iterations were measured. Reduce --warmup or use a larger validation set."
        )

    per_iteration_fps = [
        sample_count / seconds
        for sample_count, seconds in zip(samples_per_iteration, elapsed_seconds)
    ]
    total_samples = sum(samples_per_iteration)
    total_seconds = sum(elapsed_seconds)

    print("\n=== Pure inference FPS ===")
    print(f"Warmup iterations: {min(warmup, warmup + measured)}")
    print(f"Measured iterations: {measured}")
    print(f"Measured samples: {total_samples}")
    print(f"Minimum FPS: {min(per_iteration_fps):.3f}")
    print(f"Maximum FPS: {max(per_iteration_fps):.3f}")
    print(f"Average FPS: {total_samples / total_seconds:.3f}")
    print(f"Mean iteration FPS: {statistics.mean(per_iteration_fps):.3f}")
    print(f"Average latency: {1000.0 * total_seconds / measured:.3f} ms/batch")


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")
    if args.modelf is None:
        raise ValueError("--modelf must point to a model checkpoint.")
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("--warmup must be >= 0 and --iterations must be > 0.")

    data_conf = {
        "num_channels": NUM_CLASSES + 1,
        "image_size": args.image_size,
        "xbound": args.xbound,
        "ybound": args.ybound,
        "zbound": args.zbound,
        "dbound": args.dbound,
        "thickness": args.thickness,
        "angle_class": args.angle_class,
    }

    train_loader, val_loader = semantic_dataset(
        args.version,
        args.dataroot,
        args.prior_map_root,
        args.sd_map_root,
        data_conf,
        args.bsz,
        args.nworkers,
        args.multi_gpu,
        (args.satellite_img_w, args.satellite_img_h),
    )
    loader = train_loader if args.split == "train" else val_loader
    print(f"Dataset loaded (split={args.split}, samples={len(loader.dataset)}).")

    model = get_model(
        args.model,
        data_conf,
        args,
        args.instance_seg,
        args.embedding_dim,
        args.direction_pred,
        args.angle_class,
    )
    model.load_state_dict(torch.load(args.modelf, map_location="cpu"), strict=False)
    model.cuda()

    use_sd_map = not args.no_sd_map
    print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    print(f"Batch size: {args.bsz}")
    print(f"use_sd_map: {use_sd_map}")
    print(f"hdmap_finetune (mae_head): {args.hdmap_finetune}")
    print("Timing scope: model forward only (inputs already on GPU).")
    benchmark_fps(model, loader, args.warmup, args.iterations, use_sd_map=use_sd_map)


def build_parser():
    parser = argparse.ArgumentParser(description="Driver2Map pure inference FPS benchmark")
    parser.add_argument("--multi_gpu", action="store_true")
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--fusion_mode", type=str, default="seg-masked-atten", choices=["seg-masked-atten"])
    parser.add_argument("--align_fusion", action="store_true")

    parser.add_argument("--dataroot", type=str, default="dataset/nuScenes_trainval/")
    parser.add_argument("--prior_map_root", type=str, default="./satmap/prior_map_trainval")
    parser.add_argument("--sd_map_root", type=str, default="./sdmap")
    parser.add_argument("--version", type=str, default="v1.0-trainval", choices=["v1.0-trainval", "v1.0-mini"])

    parser.add_argument("--hdmap_finetune", action="store_true")
    parser.add_argument("--model", type=str, default="Driver2Map_cam")
    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--nworkers", type=int, default=2)
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--modelf", type=str, default=None)

    parser.add_argument("--max_channel", type=int, default=3)
    parser.add_argument("--CD_threshold", type=int, default=5)
    parser.add_argument("--thickness", type=int, default=5)
    parser.add_argument("--image_size", nargs=2, type=int, default=[128, 352])
    parser.add_argument("--xbound", nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument("--ybound", nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    parser.add_argument("--zbound", nargs=3, type=float, default=[-10.0, 10.0, 20.0])
    parser.add_argument("--dbound", nargs=3, type=float, default=[4.0, 45.0, 1.0])

    parser.add_argument("--instance_seg", action="store_true")
    parser.add_argument("--embedding_dim", type=int, default=16)
    parser.add_argument("--delta_v", type=float, default=0.5)
    parser.add_argument("--delta_d", type=float, default=3.0)
    parser.add_argument("--direction_pred", action="store_true")
    parser.add_argument("--angle_class", type=int, default=36)

    parser.add_argument("--scale_seg", type=float, default=1.0)
    parser.add_argument("--scale_var", type=float, default=1.0)
    parser.add_argument("--scale_dist", type=float, default=1.0)
    parser.add_argument("--scale_direction", type=float, default=0.2)
    parser.add_argument("--satellite_img_h", type=int, default=200)
    parser.add_argument("--satellite_img_w", type=int, default=400)

    parser.add_argument("--warmup", type=int, default=100, help="Untimed warmup iterations")
    parser.add_argument("--iterations", type=int, default=100, help="Number of timed iterations")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"],
                        help="Dataset split to use (train has more samples for mini)")
    parser.add_argument("--no_sd_map", action="store_true", help="Disable SD map fusion (SatforHDMap baseline)")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
