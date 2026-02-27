#!/usr/bin/env python3
import os
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description="Count GEN1 samples (unique timestamp-based) using project loader.")
    parser.add_argument("--data_dir", type=str, default="/home/jiaorunyi/dataset/gen1",
                        help="Path to GEN1 dataset root. Should contain train/ and val/ subfolders.")
    parser.add_argument("--size", type=int, default=320, help="Input size (h=w). Must be multiple of 32.")
    parser.add_argument("--tm", type=int, default=4, help="Number of micro slices (Tm).")
    parser.add_argument("--aggregation", type=str, default="micro_sum",
                        choices=["sum", "micro_sum", "voxel_grid", "voxel_cube", "timesurface"],
                        help="Event aggregation method.")
    parser.add_argument("--measure", type=str, default="count",
                        choices=["count", "timesurface"], help="Per-event measure (if applicable).")
    parser.add_argument("--window_ms", type=int, default=-200,
                        help="Relative window in milliseconds for GEN1 (negative means [t+window_ms, t]).")
    args = parser.parse_args()

    # Ensure we can import the project modules when running this file directly
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from yolox.data.datasets.gen1 import GEN1Dataset, GEN1_CLASSES

    input_size = (args.size, args.size)
    slice_args = dict(
        aggregation=args.aggregation,
        overlap=0,
        num_slice=1,           # macro slices; keep 1 to focus on per-timestamp window
        micro_slice=args.tm,   # Tm
        measure=args.measure,
        window=(args.window_ms * 1000, 0)
    )

    # Build split paths; by default, count train+val like training loader does
    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    splits = []
    if os.path.isdir(train_dir):
        splits.append(("train", [train_dir]))
    if os.path.isdir(val_dir):
        splits.append(("val", [val_dir]))
    test_dir = os.path.join(args.data_dir, "test")
    if os.path.isdir(test_dir):
        splits.append(("test", test_dir))

    if not splits:
        print(f"No valid splits found under {args.data_dir} (expected train/ val/ or test/ dirs).")
        sys.exit(1)

    total = 0
    for name, path in splits:
        ds = GEN1Dataset(data_path=path,
                         class_names=GEN1_CLASSES,
                         input_size=input_size,
                         random_aug=False,
                         letterbox_image=True,
                         map_val=False,
                         **slice_args)
        num_samples = len(ds)
        total += num_samples
        print(f"{name}: {num_samples}")

    print(f"total: {total}")


if __name__ == "__main__":
    main()


