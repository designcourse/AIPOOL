"""Extract ball crops from recorded training videos.

Reads videos from data/videos/, detects balls in each frame using the
shared detection utility, and saves 96x96 crops to data/crops/{ball_number}/.

Usage:
    python extract.py [--sample-interval 5]
"""

import argparse
import glob
import os
import cv2
from detect import detect_balls


def extract_from_video(video_path, ball_number, output_dir, sample_interval):
    """Extract ball crops from a single video.

    Args:
        video_path: Path to the video file.
        ball_number: Ball number string (used for folder name).
        output_dir: Base output directory for crops.
        sample_interval: Process every Nth frame.

    Returns:
        Number of crops extracted.
    """
    crop_dir = os.path.join(output_dir, ball_number)

    # Clear old crops for this ball so re-recordings start fresh.
    if os.path.exists(crop_dir):
        for old_file in glob.glob(os.path.join(crop_dir, "*.png")):
            os.remove(old_file)

    os.makedirs(crop_dir, exist_ok=True)
    crop_count = 0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  Error: Could not open {video_path}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    new_crops = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_interval == 0:
            detections = detect_balls(frame)
            for _, _, _, _, crop in detections:
                save_path = os.path.join(crop_dir, f"frame_{crop_count:05d}.png")
                cv2.imwrite(save_path, crop)
                crop_count += 1
                new_crops += 1

        frame_idx += 1

    cap.release()
    return new_crops


def main():
    parser = argparse.ArgumentParser(description="Extract ball crops from training videos")
    parser.add_argument("--sample-interval", type=int, default=5,
                        help="Process every Nth frame (default: 5)")
    parser.add_argument("--video-dir", default="data/videos",
                        help="Directory containing training videos")
    parser.add_argument("--output-dir", default="data/crops",
                        help="Output directory for crops")
    args = parser.parse_args()

    video_files = sorted(glob.glob(os.path.join(args.video_dir, "*.mp4")))
    if not video_files:
        print(f"No videos found in {args.video_dir}/")
        print("Run capture.py first to record training videos.")
        return

    print(f"Found {len(video_files)} video(s)")
    print(f"Sampling every {args.sample_interval} frames\n")

    total = 0
    for video_path in video_files:
        filename = os.path.basename(video_path)
        ball_number = os.path.splitext(filename)[0]

        # Skip temp files.
        if ball_number.startswith("_"):
            continue

        print(f"Processing {filename} (ball {ball_number})...")
        count = extract_from_video(video_path, ball_number, args.output_dir,
                                   args.sample_interval)
        print(f"  Extracted {count} crops")
        total += count

    print(f"\nTotal crops extracted: {total}")

    # Print summary of crops per ball.
    print("\nCrops per ball:")
    crop_dirs = sorted(glob.glob(os.path.join(args.output_dir, "*")))
    for d in crop_dirs:
        if os.path.isdir(d):
            n = len(glob.glob(os.path.join(d, "*.png")))
            print(f"  Ball {os.path.basename(d)}: {n} crops")


if __name__ == "__main__":
    main()
