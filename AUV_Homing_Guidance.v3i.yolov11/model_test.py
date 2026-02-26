import cv2.videoio_registry
from ultralytics import YOLO
import cv2


model = YOLO('homingv1.pt')


results = model.track(source=2,show=True)