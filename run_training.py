import yaml
from ultralytics import YOLO

# Path where your dataset YAML and data folders are
root = r"D:\ML PROJECT , Military object identification system\KIIT-MiTA"

# Load your YAML
yml_file_path = f"{root}\\KIIT-MiTA.yml"
with open(yml_file_path, 'r') as file:
    data = yaml.safe_load(file)

# Make sure the paths in YAML point to correct local folders
data['train'] = rf"{root}\train\images"
data['val']   = rf"{root}\valid\images"
data['test']  = rf"{root}\test\images"

# Save the updated config
output_path = r"D:\ML PROJECT , Military object identification system\updated_config.yml"
with open(output_path, 'w') as file:
    yaml.dump(data, file, default_flow_style=False)

# Load YOLO11 model — choose the variant you want (nano, small, etc.)
model = YOLO("yolo11n.pt")

# Train using YOLO11
train_results = model.train(
    data=output_path,
    epochs=10,
    imgsz=480,
    device="cpu"   # since you have AMD GPU or no CUDA
)
