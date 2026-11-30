import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import time
# Load the AI pose detection model
print("Loading AI model...")
model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/lightning/4"
)
movenet = model.signatures["serving_default"]
# Target poses:
# Left elbow, right elbow, left shoulder, right shoulder
poses = [
    ("T POSE", [180, 180, 90, 90]),
    ("HANDS UP", [180, 180, 180, 180]),
    ("GOALPOST", [90, 90, 90, 90]),
    ("ARMS DOWN", [180, 180, 0, 0])
]
# Body points to connect
connections = [
    (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]
# Calculate the angle between three body points
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    angle = np.degrees(
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
    return angle
# Compare player angles with target angles
def calculate_similarity(player, target):
    difference = np.abs(
        np.array(player) - np.array(target)
    )
    average_error = np.mean(difference)
    similarity = 100 - (average_error / 180 * 100)
    return max(0, similarity)
# Draw the target pose
def draw_target(panel, name):
    shoulder_left = (80, 140)
    shoulder_right = (240, 140)
    if name == "T POSE":
        left_elbow, left_wrist = (40, 140), (5, 140)
        right_elbow, right_wrist = (280, 140), (315, 140)
    elif name == "HANDS UP":
        left_elbow, left_wrist = (80, 85), (80, 30)
        right_elbow, right_wrist = (240, 85), (240, 30)
    elif name == "GOALPOST":
        left_elbow, left_wrist = (30, 140), (30, 65)
        right_elbow, right_wrist = (290, 140), (290, 65)
    else:
        left_elbow, left_wrist = (80, 195), (80, 250)
        right_elbow, right_wrist = (240, 195), (240, 250)
    color = (0, 255, 255)
    cv2.circle(panel, (160, 85), 30, color, 3)
    lines = [
        (shoulder_left, shoulder_right),
        (shoulder_left, left_elbow),
        (left_elbow, left_wrist),
        (shoulder_right, right_elbow),
        (right_elbow, right_wrist),
        (shoulder_left, (80, 260)),
        (shoulder_right, (240, 260)),
        ((80, 260), (240, 260)),
        ((80, 260), (65, 390)),
        ((240, 260), (255, 390))
    ]
    for start, end in lines:
        cv2.line(panel, start, end, color, 4)
# Open the webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
score = 0
pose_index = 0
hold_start = None
last_good_frame = None
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640, 480))
    height, width = frame.shape[:2]
    # Prepare the camera image for the AI
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = tf.image.resize_with_pad(rgb, 192, 192)
    image = tf.cast(image, dtype=tf.int32)
    image = tf.expand_dims(image, axis=0)
    # Get the 17 body keypoints
    output = movenet(image)
    keypoints = output["output_0"].numpy()[0][0]
    points = []
    # Convert AI coordinates into screen coordinates
    scale = 192 / max(width, height)
    pad_x = (192 - width * scale) / 2
    pad_y = (192 - height * scale) / 2