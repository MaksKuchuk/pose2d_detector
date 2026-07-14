import numpy as np
import cv2
import mediapipe as mp
from typing import Tuple, Dict

class Pose2DDetector:
    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_pose = mp.solutions.pose
        self.detector = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            min_detection_confidence=min_detection_confidence
        )
        
        self.mp_to_h36m = {
            0: 23, 1: 24, 2: 26, 3: 28,   # Правая нога
            4: 23, 5: 23, 6: 25, 7: 27,   # Левая нога
            9: 0,                           # Голова
            11: 12, 12: 14, 13: 16,         # Правая рука
            14: 11, 15: 13, 16: 15          # Левая рука
        }

    def detect(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w, _ = image_bgr.shape
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.detector.process(image_rgb)
        
        kpts = np.zeros((17, 2), dtype=np.float64)
        confs = np.zeros(17, dtype=np.float64)
        
        if not results.pose_landmarks:
            return kpts, confs
            
        lmks = results.pose_landmarks.landmark
        
        for h36m_idx, mp_idx in self.mp_to_h36m.items():
            kpts[h36m_idx] = [lmks[mp_idx].x * w, lmks[mp_idx].y * h]
            confs[h36m_idx] = lmks[mp_idx].visibility
            
        hip_r, hip_l = lmks[24], lmks[23]
        kpts[0] = [(hip_r.x + hip_l.x) * 0.5 * w, (hip_r.y + hip_l.y) * 0.5 * h]
        confs[0] = min(hip_r.visibility, hip_l.visibility)
        
        shoulder_mid = [(lmks[12].x + lmks[11].x) * 0.5 * w, (lmks[12].y + lmks[11].y) * 0.5 * h]
        kpts[8] = shoulder_mid # Neck
        confs[8] = min(lmks[12].visibility, lmks[11].visibility)
        kpts[7] = (kpts[0] + kpts[8]) * 0.5 # Spine1
        confs[7] = min(confs[0], confs[8])
        
        return kpts, confs