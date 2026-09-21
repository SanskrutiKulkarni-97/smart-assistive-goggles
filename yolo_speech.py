import cv2
import threading
import tempfile
import pygame
import os
from gtts import gTTS
from ultralytics import YOLO
import torch
import time
import speech_recognition as sr

pygame.mixer.init()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = YOLO(r"C:\Users\sansk\yolov8n.pt")

speech_lock = threading.Lock()

spoken_objects_info = {}
MAX_ANNOUNCE_COUNT = 2
COOLDOWN_SECONDS = 10

MIN_BBOX_SIZE = 80
MIN_DISTANCE_CM = 20
MAX_DISTANCE_CM = 200

FOCAL_LENGTH = 200

KNOWN_WIDTHS = {
    "person": 40,
    "bottle": 7,
    "cell phone": 8,
    "car": 170,
    "dog": 50,
    "cat": 25,
}

OBJECT_ALIASES = {
    "puppy": "dog",
    "kitty": "cat",
    "phone": "cell phone",
}

PET_LABELS = ["dog", "cat"]

requested_object = None
request_lock = threading.Lock()

# You must know or estimate your camera’s horizontal FOV (in degrees)
CAMERA_HORIZONTAL_FOV = 60.0  # example — change to your camera’s FOV

def text_to_speech(text):
    with speech_lock:
        print(f"Announcing: {text}")
        tts = gTTS(text=text, lang='en')
        file_path = tempfile.NamedTemporaryFile(suffix='.mp3', delete=False).name
        tts.save(file_path)
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        pygame.mixer.music.stop()
        os.remove(file_path)

def estimate_distance(known_width_cm, bbox_width_px):
    if bbox_width_px == 0:
        return float('inf')
    return (known_width_cm * FOCAL_LENGTH) / bbox_width_px

def listen_for_commands():
    global requested_object
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    while True:
        with mic as source:
            print("Listening for commands... Say 'Where is my [object]'")
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source)

        try:
            command = recognizer.recognize_google(audio).lower()
            print(f"Recognized command: {command}")

            if command.startswith("where is your") or command.startswith("where is my"):
                words = command.split()
                if len(words) >= 4:
                    obj_name = words[-1]
                    obj_name = OBJECT_ALIASES.get(obj_name, obj_name)
                    with request_lock:
                        requested_object = obj_name
        except sr.UnknownValueError:
            print("Could not understand audio")
        except sr.RequestError as e:
            print(f"Speech recognition service error: {e}")

        time.sleep(1)

def object_detection():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_count = 0
    global spoken_objects_info, requested_object

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from webcam. Exiting...")
            break

        frame_count += 1
        if frame_count % 3 != 0:
            continue

        h, w = frame.shape[:2]
        image_center_x = w / 2

        resized_frame = cv2.resize(frame, (640, 480))
        results = model(resized_frame, stream=True)

        detected_objects = set()
        object_distances = {}
        object_positions = {}  # store bbox centers: label -> (center_x, center_y)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                bbox_width = x2 - x1
                bbox_height = y2 - y1

                if label in KNOWN_WIDTHS and bbox_width > 0:
                    distance_cm = estimate_distance(KNOWN_WIDTHS[label], bbox_width)
                    object_distances[label] = distance_cm
                else:
                    distance_cm = None

                if conf > 0.3 and (bbox_width > MIN_BBOX_SIZE or bbox_height > MIN_BBOX_SIZE):
                    if distance_cm is None or (MIN_DISTANCE_CM <= distance_cm <= MAX_DISTANCE_CM):
                        detected_objects.add(label)
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2
                        object_positions[label] = (center_x, center_y)

                        disp_dist = f"{int(distance_cm)}cm" if distance_cm is not None else "n/a"
                        display_label = f"{label} ({conf:.2f}, {disp_dist})"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, display_label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        print("Detected:", detected_objects)
        detected_objects_tuple = tuple(sorted(detected_objects))
        current_time = time.time()

        # Auto-announce pets (you can skip if voice command covers)
        pet_in_frame = [obj for obj in detected_objects_tuple if obj in PET_LABELS]
        if pet_in_frame:
            count, last_time = spoken_objects_info.get(tuple(pet_in_frame), (0, 0))
            if count < MAX_ANNOUNCE_COUNT and (current_time - last_time) > COOLDOWN_SECONDS:
                speech_msg = ", ".join([
                    f"A {pet} is at about {int(object_distances.get(pet, 0))} cm"
                    if pet in object_distances else f"A {pet} is detected"
                    for pet in pet_in_frame
                ])
                threading.Thread(target=text_to_speech, args=(speech_msg,)).start()
                spoken_objects_info[tuple(pet_in_frame)] = (count + 1, current_time)
        else:
            spoken_objects_info.clear()

        # Handle voice command
        with request_lock:
            if requested_object is not None:
                print("Requested:", requested_object)
                if requested_object in detected_objects:
                    dist = object_distances.get(requested_object, None)
                    center = object_positions.get(requested_object, (None, None))
                    if center[0] is not None:
                        # direction: left or right or center
                        cx = center[0]
                        dx = cx - image_center_x
                        threshold_px = w * 0.1  # threshold: 10% of image width
                        direction = "in front"
                        if dx < -threshold_px:
                            direction = "to your left"
                        elif dx > threshold_px:
                            direction = "to your right"

                        angle = (dx / image_center_x) * (CAMERA_HORIZONTAL_FOV / 2)
                        # build announcement
                        if dist is not None:
                            speech_text = (
                                f"Your {requested_object} is approximately {int(dist)} centimeters away, "
                                f"{direction} (angle {angle:.1f}°)."
                            )
                        else:
                            speech_text = f"Your {requested_object} is detected {direction}."
                    else:
                        speech_text = f"Your {requested_object} is detected."
                    threading.Thread(target=text_to_speech, args=(speech_text,)).start()
                else:
                    threading.Thread(target=text_to_speech,
                        args=(f"I cannot see your {requested_object} right now.",)).start()
                requested_object = None

        cv2.imshow("YOLOv8 Object Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    listener_thread = threading.Thread(target=listen_for_commands, daemon=True)
    listener_thread.start()
    object_detection()
