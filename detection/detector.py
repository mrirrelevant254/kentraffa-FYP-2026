import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from ultralytics import YOLO
from collections import defaultdict
import time

from utils.zone_counter import ZoneCounter
from control.signal_controller import AdaptiveSignalController


# Kenyan vehicle classes we care about
VEHICLE_CLASSES = {
    'car': 'car',
    'motorcycle': 'boda-boda',
    'bus': 'matatu',
    'truck': 'truck',
    'bicycle': 'bicycle',
}

# COCO class ids for vehicles only
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class TrafficDetector:
    def __init__(self, model_path='models/yolov8n.pt', confidence=0.4):
        """
        Initialize the detector.
        model_path: path to YOLO weights
        confidence: minimum confidence threshold
        """
        print(f"[INFO] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.vehicle_counts = defaultdict(int)

    def detect_frame(self, frame):
        """
        Run detection on a single frame.
        Returns annotated frame and list of detections.
        """
        results = self.model(frame, conf=self.confidence, verbose=False)[0]
        detections = []

        for box in results.boxes:
            class_id = int(box.cls[0])
            class_name = self.model.names[class_id]

            # Only process vehicle classes
            if class_id not in VEHICLE_CLASS_IDS:
                continue

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = VEHICLE_CLASSES.get(class_name, class_name)

            detections.append({
                'label': label,
                'confidence': confidence,
                'bbox': (x1, y1, x2, y2),
                'center': ((x1 + x2) // 2, (y1 + y2) // 2)
            })

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2
            )

        # Draw total vehicle count on frame
        count_text = f"Vehicles detected: {len(detections)}"
        cv2.putText(frame, count_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return frame, detections

    def process_video(self, source=0, output_path=None):
        """
        Process a video file or webcam.
        source: 0 for webcam, or path to video file
        output_path: optional path to save annotated video
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video source: {source}")
            return

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 30

        zone_counter = ZoneCounter(width, height)
        controller   = AdaptiveSignalController()

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"[INFO] Saving output to: {output_path}")

        print("[INFO] Starting detection. Press 'q' to quit.")
        frame_count = 0
        start_time  = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ── Detection ──────────────────────────────────────────────────
            frame, detections = self.detect_frame(frame)

            # ── Zone counting ──────────────────────────────────────────────
            counts  = zone_counter.count_vehicles(detections)
            frame   = zone_counter.draw_zones(frame)

            # ── Adaptive signal control ────────────────────────────────────
            signals = controller.update(counts)
            status  = controller.get_status()

            # Draw signal states on frame
            y = 100
            for direction, colour in signals.items():
                col = (0, 255, 0)   if colour == "GREEN"  else \
                      (0, 255, 255) if colour == "YELLOW" else \
                      (0, 0, 255)
                cv2.putText(frame, f"{direction}: {colour}",
                            (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                y += 25

            # Draw remaining green time
            cv2.putText(frame,
                        f"Remaining: {status['remaining']}s",
                        (10, y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            frame_count += 1

            # Print counts every 30 frames
            if frame_count % 30 == 0:
                print(f"[COUNTS]  {counts}")
                print(f"[SIGNALS] {signals}")
                print(f"[STATUS]  Green={status['active_directions']} "
                      f"Remaining={status['remaining']}s")
                print("-" * 55)

            # Show FPS
            elapsed  = time.time() - start_time
            fps_live = frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(frame, f"FPS: {fps_live:.1f}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)

            if writer:
                writer.write(frame)

            cv2.imshow("KenTraffa - Adaptive Traffic Control", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Quit signal received.")
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        elapsed  = time.time() - start_time
        fps_live = frame_count / elapsed if elapsed > 0 else 0
        print(f"\n[INFO] Processed {frame_count} frames in "
              f"{elapsed:.1f}s ({fps_live:.1f} FPS avg)")

        # Print final signal log
        print("\n[SIGNAL LOG]")
        for entry in controller.log:
            print(f"  {entry['timestamp']} | {entry['directions']} | "
                  f"Green={entry['green_duration']}s | "
                  f"Actual={entry['actual_elapsed']}s")


if __name__ == "__main__":
    detector = TrafficDetector(model_path='models/yolov8n.pt', confidence=0.4)
    # Change source to 0 for webcam
    detector.process_video(source='data/raw/nairobi_test.mp4')