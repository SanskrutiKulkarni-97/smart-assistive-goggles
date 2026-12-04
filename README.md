# Smart Assistive Goggles

🏅 **Top 30 teams: VIT Chennai's internal hackathon for Smart India Hackathon 2025**

A voice-driven vision assistant for visually impaired users. A camera on the goggles runs **YOLOv8** object detection in real time; the user asks *"Where is my bottle?"* and hears back how far away it is and in which direction.

## Features

- **Real-time object detection** with YOLOv8 (80 everyday object classes), GPU-accelerated when CUDA is available
- **Voice queries**: say *"Where is my [object]?"*; aliases such as "phone", "puppy" and "kitty" are understood
- **Distance estimation** from bounding-box width using a pinhole-camera model (for people, bottles, phones, cars, dogs and cats)
- **Direction and angle**: answers say whether the object is to the left, to the right or in front, with an angle based on the camera's field of view
- **Spoken answers** using text-to-speech, e.g. *"Your bottle is approximately 85 centimeters away, to your left."*
- **Pet alerts**: announces dogs and cats automatically, with a cooldown so it doesn't repeat itself
- **Noise filtering**: ignores low-confidence detections, tiny boxes and objects outside the 20–200 cm range

## How it works

```
Microphone → speech recognition → parse "where is my X"
                                          ↓
Camera → YOLOv8 → distance + direction → answer → text-to-speech → speaker
```

Speech recognition and detection run in separate threads, so listening never blocks the video loop.

## Tech stack

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · SpeechRecognition · gTTS · pygame

## Run it

```bash
git clone https://github.com/SanskrutiKulkarni-97/smart-assistive-goggles.git
cd smart-assistive-goggles
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python yolo_speech.py
```

The YOLOv8 weights (`yolov8n.pt`) download automatically on the first run. Press **q** to quit.

**Notes**
- Built and tested on Windows. The camera opens with `cv2.VideoCapture(1, cv2.CAP_DSHOW)`, where index `1` is an external USB camera; use `0` for a built-in webcam.
- Speech recognition (Google Web Speech) and gTTS need an internet connection.
- For accurate distances, calibrate `FOCAL_LENGTH` and `CAMERA_HORIZONTAL_FOV` for your camera.


## Background

I built this for VIT Chennai's internal hackathon for Smart India Hackathon 2025. Our team placed in the **top 30**, which qualified us to apply to SIH 2025 from VIT Chennai. (We went on to win the SIH 2025 Grand Finale with a separate project, for problem statement 22147.)
