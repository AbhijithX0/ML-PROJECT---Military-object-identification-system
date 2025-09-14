#This line imports the main YOLO class from the Ultralytics library. This class is what you use to create and manage your models.👇
from ultralytics import YOLO

# This line initializes a YOLO model using a pre-trained weights file named yolo11n.pt. The .pt extension stands for PyTorch, indicating the framework the model is built on.👇 
model = YOLO("yolo11n.pt")