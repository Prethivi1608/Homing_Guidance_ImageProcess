from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(data="/home/prethivi/NIOT/AUV_Integration/Homing/Workspace/AUV_Homing_Guidance.v3i.yolov11/data.yaml",epochs=60,imgsz=640)

model.save("/home/prethivi/NIOT/AUV_Integration/Homing/Workspace/homingv1.pt")