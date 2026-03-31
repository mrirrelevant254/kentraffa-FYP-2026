import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class Zone:
    name: str
    polygon: np.ndarray        # 4 corner points
    color: Tuple[int, int, int]
    vehicle_count: int = 0
    vehicles: List[dict] = field(default_factory=list)


class ZoneCounter:
    def __init__(self, frame_width: int, frame_height: int):
        """
        Divides the frame into 4 approach zones matching a 4-arm intersection.
        Zones are defined as polygons covering each approach direction.
        """
        w, h = frame_width, frame_height
        cx, cy = w // 2, h // 2  # center point

        # Define 4 approach zones as polygons
        # Each covers one arm of the intersection
        self.zones = {
            'NORTH': Zone(
                name='NORTH',
                polygon=np.array([[cx//2, 0], [cx + cx//2, 0],
                                  [cx + cx//4, cy//2], [cx - cx//4, cy//2]]),
                color=(0, 255, 255)   # yellow
            ),
            'SOUTH': Zone(
                name='SOUTH',
                polygon=np.array([[cx//2, h], [cx + cx//2, h],
                                  [cx + cx//4, cy + cy//2], [cx - cx//4, cy + cy//2]]),
                color=(255, 0, 255)   # magenta
            ),
            'EAST': Zone(
                name='EAST',
                polygon=np.array([[w, cy//2], [w, cy + cy//2],
                                  [cx + cx//4, cy + cy//4], [cx + cx//4, cy - cy//4]]),
                color=(0, 165, 255)   # orange
            ),
            'WEST': Zone(
                name='WEST',
                polygon=np.array([[0, cy//2], [0, cy + cy//2],
                                  [cx - cx//4, cy + cy//4], [cx - cx//4, cy - cy//4]]),
                color=(255, 255, 0)   # cyan
            ),
        }

    def reset_counts(self):
        """Reset all zone counts at the start of each cycle."""
        for zone in self.zones.values():
            zone.vehicle_count = 0
            zone.vehicles = []

    def point_in_zone(self, point: Tuple[int, int], zone: Zone) -> bool:
        """Check if a point (vehicle center) is inside a zone polygon."""
        result = cv2.pointPolygonTest(zone.polygon, point, False)
        return result >= 0

    def count_vehicles(self, detections: list) -> Dict[str, int]:
        """
        Assign each detected vehicle to a zone based on its center point.
        Returns a dict of zone name -> vehicle count.
        """
        self.reset_counts()

        for detection in detections:
            cx, cy = detection['center']
            for zone in self.zones.values():
                if self.point_in_zone((cx, cy), zone):
                    zone.vehicle_count += 1
                    zone.vehicles.append(detection)
                    break  # a vehicle belongs to only one zone

        return {name: zone.vehicle_count for name, zone in self.zones.items()}

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Draw zone overlays on the frame."""
        overlay = frame.copy()

        for zone in self.zones.values():
            # Fill zone with semi-transparent color
            cv2.fillPoly(overlay, [zone.polygon], zone.color)

            # Draw zone border
            cv2.polylines(frame, [zone.polygon], True, zone.color, 2)

            # Calculate zone label position (centroid)
            M = cv2.moments(zone.polygon)
            if M['m00'] != 0:
                label_x = int(M['m10'] / M['m00'])
                label_y = int(M['m01'] / M['m00'])
            else:
                label_x, label_y = zone.polygon[0]

            # Draw zone name and count
            cv2.putText(frame, f"{zone.name}",
                        (label_x - 30, label_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone.color, 2)
            cv2.putText(frame, f"Count: {zone.vehicle_count}",
                        (label_x - 35, label_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, zone.color, 2)

        # Blend overlay for transparency
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        return frame

    def get_counts(self) -> Dict[str, int]:
        return {name: zone.vehicle_count for name, zone in self.zones.items()}

    def get_busiest_zone(self) -> str:
        """Returns the zone with the most vehicles."""
        counts = self.get_counts()
        return max(counts, key=counts.get)