from src.core.interfaces import IPersonTracker
from src.core.schemas import DetectionPacket, FrameData, TrackedPerson, Detection
from ultralytics import YOLO
import cv2 as cv
import supervision as sv
from trackers import ByteTrackTracker
import numpy as np




class PersonTracker(IPersonTracker):
    def __init__(self):
        self.tracker = ByteTrackTracker()

    def update(self, packet: DetectionPacket) -> list[TrackedPerson]:
        """
        Update the tracker with a new detection packet.

        Args:
            packet (DetectionPacket): The detection packet containing detected persons.

        Returns:
            list[TrackedPerson]: A list of tracked people after updating the tracker.
        """

        self.frame_id = packet.frame.frame_id
        self.timestamp = packet.frame.timestamp
        self.image = packet.frame.image
        self.detections = packet.detections
        output: list[TrackedPerson] = []

        if self.detections[0].bbox:
            bboxes = np.array([d.bbox for d in self.detections][0]) #valid type for supervision
            confidence_scores = np.array([d.confidence for d in self.detections][0]) #valid type for supervision

            detections = sv.Detections(xyxy=bboxes, confidence=confidence_scores)
            detections = self.tracker.update(detections=detections)

            crops = []
            for i in detections.xyxy:
                image_crop = self.image[i[1]:i[3], i[0]:i[2]].copy()
                crops.append(image_crop)

            output.append(TrackedPerson(
                        frame_id=self.frame_id,
                        timestamp=self.timestamp,
                        track_id=detections.tracker_id,
                        person_id=detections.tracker_id,
                        bbox=detections.xyxy,
                        crop=np.array(crops)
                    ))
        
        
        return output











