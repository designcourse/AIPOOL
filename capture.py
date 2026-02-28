"""Live video capture for recording pool ball training data.

Usage:
    python capture.py [--camera 0]

Controls:
    S - Start/stop recording
    C - Enter calibration mode (tune HSV range for felt detection)
    Q - Quit
"""

import argparse
import os
import cv2
import numpy as np
from detect import FELT_HSV_LOW, FELT_HSV_HIGH


def nothing(_):
    pass


def run_calibration(cap):
    """Interactive HSV calibration for blue felt detection."""
    cv2.namedWindow("Calibration")
    cv2.createTrackbar("H Low", "Calibration", FELT_HSV_LOW[0], 179, nothing)
    cv2.createTrackbar("S Low", "Calibration", FELT_HSV_LOW[1], 255, nothing)
    cv2.createTrackbar("V Low", "Calibration", FELT_HSV_LOW[2], 255, nothing)
    cv2.createTrackbar("H High", "Calibration", FELT_HSV_HIGH[0], 179, nothing)
    cv2.createTrackbar("S High", "Calibration", FELT_HSV_HIGH[1], 255, nothing)
    cv2.createTrackbar("V High", "Calibration", FELT_HSV_HIGH[2], 255, nothing)

    print("Calibration mode - adjust sliders to mask the blue felt.")
    print("The white area in the mask should cover the felt only.")
    print("Press Q to exit calibration and print the values.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        h_lo = cv2.getTrackbarPos("H Low", "Calibration")
        s_lo = cv2.getTrackbarPos("S Low", "Calibration")
        v_lo = cv2.getTrackbarPos("V Low", "Calibration")
        h_hi = cv2.getTrackbarPos("H High", "Calibration")
        s_hi = cv2.getTrackbarPos("S High", "Calibration")
        v_hi = cv2.getTrackbarPos("V High", "Calibration")

        low = np.array([h_lo, s_lo, v_lo])
        high = np.array([h_hi, s_hi, v_hi])
        mask = cv2.inRange(hsv, low, high)

        # Show original and mask side by side.
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combined = np.hstack([frame, mask_bgr])
        scale = min(1.0, 1280 / combined.shape[1])
        if scale < 1.0:
            combined = cv2.resize(combined, None, fx=scale, fy=scale)

        cv2.imshow("Calibration", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break

    cv2.destroyWindow("Calibration")
    print(f"\nCalibrated HSV values:")
    print(f"  FELT_HSV_LOW  = np.array([{h_lo}, {s_lo}, {v_lo}])")
    print(f"  FELT_HSV_HIGH = np.array([{h_hi}, {s_hi}, {v_hi}])")
    print("Update these values in detect.py if needed.\n")


def main():
    parser = argparse.ArgumentParser(description="Capture pool ball training videos")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    args = parser.parse_args()

    os.makedirs("data/videos", exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        return

    # Elgato HD60 Pro requires explicit resolution + MJPG to grab frames.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, test_frame = cap.read()
    if not ret:
        print("Error: Camera opened but cannot read frames.")
        cap.release()
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    print(f"Camera: {width}x{height} @ {fps:.0f} fps")

    recording = False
    writer = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    print("\nControls:")
    print("  S - Start/stop recording")
    print("  C - Calibration mode (tune HSV for felt)")
    print("  Q - Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        if recording:
            writer.write(frame)
            cv2.circle(display, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(display, "REC", (50, 38), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

        cv2.imshow("Capture", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            break

        elif key == ord("s") or key == ord("S"):
            if not recording:
                # Start recording.
                recording = True
                temp_path = "data/videos/_temp_recording.mp4"
                writer = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))
                print("Recording started... roll the ball around.")
                print("Press S again to stop.")
            else:
                # Stop recording.
                recording = False
                writer.release()
                writer = None
                print("Recording stopped.")

                # Prompt for ball number.
                ball_number = input("Enter ball number: ").strip()
                if ball_number:
                    final_path = f"data/videos/{ball_number}.mp4"
                    os.replace("data/videos/_temp_recording.mp4", final_path)
                    print(f"Saved to {final_path}\n")
                else:
                    os.remove("data/videos/_temp_recording.mp4")
                    print("No ball number entered, recording discarded.\n")

        elif key == ord("c") or key == ord("C"):
            if recording:
                print("Stop recording first before calibrating.")
            else:
                run_calibration(cap)

    if writer is not None:
        writer.release()
        if os.path.exists("data/videos/_temp_recording.mp4"):
            os.remove("data/videos/_temp_recording.mp4")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
