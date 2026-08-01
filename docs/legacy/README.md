# Legacy — `webcam_server.py`

This project was originally trained and run inside **WSL2 (Ubuntu)**. WSL2's Linux
kernel does not have native access to USB devices like a webcam — so the notebook
running inside WSL couldn't call `cv2.VideoCapture(0)` and get anything back.

`webcam_server.py` was the workaround: a small **Flask server run natively on Windows**
(where the webcam driver is actually accessible). It captures frames with OpenCV,
encodes them as JPEG, and streams them over HTTP (`/video`, MJPEG). The WSL-side
notebook then pointed `cv2.VideoCapture()` at that HTTP stream instead of a camera
index.

```
Windows (webcam_server.py, Flask, port 5000)
        │  MJPEG stream over HTTP
        ▼
WSL2 (Jupyter notebook, cv2.VideoCapture("http://...:5000/video"))
```

In practice this connection was fragile — it depended on both processes running,
correct IPs/ports, and the WSL2 network bridge staying up. It routinely failed with
`Connection refused`.

## Why it's archived, not deleted

The current notebook (`notebooks/emotion_recognition.ipynb`) uses `cv2.VideoCapture(0)`
directly, which works when the notebook's Python kernel runs **natively on Windows**
(e.g. a Windows Anaconda environment) instead of inside WSL2 — no relay needed.

This script is kept here as reference in case the project is ever run purely inside
WSL2 again (e.g. training on WSL2 for GPU/CUDA reasons, while still wanting live
webcam inference) — in that specific case, this Windows-side relay is still the
correct pattern, and can be revived as-is.

## Usage (if needed again)

Run on the **Windows** side (not inside WSL):

```bash
python webcam_server.py
```

Then, from the WSL2 notebook, point OpenCV at the stream:

```python
cap = cv2.VideoCapture("http://<windows-host-ip>:5000/video")
```
