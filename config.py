import os
import numpy as np

H36M_ROOT = "dataset/"
SUBJECTS_TRAIN = ["S1", "S5", "S6", "S7", "S8"]
SUBJECTS_TEST = ["S9", "S11"]

JOINT_NAMES = [
    "Pelvis", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
    "Spine1", "Neck", "Head", "Site", "LShoulder", "LElbow", "LWrist",
    "RShoulder", "RElbow", "RWrist"
]

SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3),        # Правая нога
    (0, 4), (4, 5), (5, 6),        # Левая нога
    (0, 7), (7, 8), (8, 9), (9, 10), # Позвоночник и голова
    (8, 11), (11, 12), (12, 13),   # Левая рука
    (8, 14), (14, 15), (15, 16)    # Правая рука
]

CAMERA_IDS = [54138969, 55011271, 58860488, 60457274]