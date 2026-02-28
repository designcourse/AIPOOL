"""Probe all available cameras - find the Elgato capture card."""

import subprocess
import sys
import cv2

print(f"OpenCV version: {cv2.__version__}\n")

# Step 1: Use ffmpeg to list DirectShow devices (most reliable way to find Elgato).
print("=" * 60)
print("STEP 1: Listing DirectShow devices via ffmpeg")
print("=" * 60)
try:
    result = subprocess.run(
        ["ffmpeg", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True, text=True, timeout=10
    )
    # ffmpeg prints device list to stderr.
    output = result.stderr
    print(output)
except FileNotFoundError:
    print("ffmpeg not found - install it or skip to step 2.\n")
    output = ""
except Exception as e:
    print(f"ffmpeg error: {e}\n")
    output = ""

# Step 2: Try opening by index with MSMF, setting resolution before first read.
print("=" * 60)
print("STEP 2: Trying camera indices 0-4 with MSMF (set resolution before read)")
print("=" * 60)

resolutions = [
    (1920, 1080, 30),
    (1920, 1080, 24),  # BMPCC4K often outputs 23.98/24fps
    (1920, 1080, 25),
    (1280, 720, 30),
    (1280, 720, 60),
    (3840, 2160, 24),
    (3840, 2160, 30),
]

for cam_idx in range(5):
    print(f"\n--- Camera index {cam_idx} ---")

    # Quick open test.
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("  Cannot open, skipping")
        cap.release()
        continue

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    print(f"  Defaults: {w}x{h} @ {fps}fps, fourcc={fourcc_str}")
    cap.release()

    # Try each resolution combo.
    for rw, rh, rfps in resolutions:
        cap2 = cv2.VideoCapture(cam_idx, cv2.CAP_MSMF)
        if not cap2.isOpened():
            break
        cap2.set(cv2.CAP_PROP_FRAME_WIDTH, rw)
        cap2.set(cv2.CAP_PROP_FRAME_HEIGHT, rh)
        cap2.set(cv2.CAP_PROP_FPS, rfps)
        cap2.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        ret, frame = cap2.read()
        status = f"OK shape={frame.shape}" if (ret and frame is not None) else "FAILED"
        print(f"  MSMF {rw}x{rh}@{rfps} MJPG: {status}")
        cap2.release()
        if ret:
            break  # Found a working combo, stop

        # Also try NV12/YUY2 (common for capture cards).
        for codec in ["NV12", "YUY2"]:
            cap3 = cv2.VideoCapture(cam_idx, cv2.CAP_MSMF)
            if not cap3.isOpened():
                break
            cap3.set(cv2.CAP_PROP_FRAME_WIDTH, rw)
            cap3.set(cv2.CAP_PROP_FRAME_HEIGHT, rh)
            cap3.set(cv2.CAP_PROP_FPS, rfps)
            cap3.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
            ret, frame = cap3.read()
            status = f"OK shape={frame.shape}" if (ret and frame is not None) else "FAILED"
            print(f"  MSMF {rw}x{rh}@{rfps} {codec}: {status}")
            cap3.release()
            if ret:
                break
        if ret:
            break

# Step 3: Try opening Elgato by device name if ffmpeg found it.
print("\n" + "=" * 60)
print("STEP 3: Trying to open by device name via DSHOW")
print("=" * 60)

# Parse device names from ffmpeg output.
device_names = []
if output:
    for line in output.splitlines():
        # ffmpeg lists like: [dshow @ ...] "Device Name" (video)
        if "(video)" in line and '"' in line:
            name = line.split('"')[1]
            device_names.append(name)

if not device_names:
    # Common Elgato device names to try.
    device_names = [
        "Game Capture HD60 S",
        "Game Capture HD60 S+",
        "Elgato Game Capture HD",
        "Game Capture 4K60 Pro",
        "Game Capture 4K60 S+",
        "Cam Link",
        "Cam Link 4K",
        "Elgato Video Capture",
    ]
    print("No devices found via ffmpeg, trying common Elgato names...\n")
else:
    print(f"Found video devices: {device_names}\n")

for name in device_names:
    cap = cv2.VideoCapture(f"video={name}", cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f'  "{name}": cannot open')
        continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    ret, frame = cap.read()
    if ret and frame is not None:
        print(f'  "{name}": OK! shape={frame.shape}')
    else:
        print(f'  "{name}": opened but read failed')
    cap.release()

print("\nDone. Paste this output back so we can configure capture.py.")
