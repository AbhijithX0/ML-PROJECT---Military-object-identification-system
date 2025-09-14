import os, cv2, yaml, random, numpy as np
from PIL import Image
from glob import glob
from matplotlib import pyplot as plt

class Visualization:

    def __init__(self, root, data_types, n_ims, rows, cmap=None):
        # Save the dataset root path
        self.root = root
        # Number of images to visualize and how many rows in the grid
        self.n_ims, self.rows = n_ims, rows
        # Color mode (rgb or gray)
        self.cmap, self.data_types = cmap, data_types
        # Colors for class distribution plots
        self.colors = ["firebrick", "darkorange", "blueviolet"]

        # Load class names from yaml and bounding boxes from labels
        self.get_cls_names()
        self.get_bboxes()

    def get_cls_names(self):
        # Open the yaml file containing dataset info
        with open(f"{self.root}/KIIT-MiTA.yml", 'r') as file:
            data = yaml.safe_load(file)

        # Get class names (already a list in your yaml)
        class_names = data['names']

        # Map index -> class name (0:"Artillery", 1:"Missile", etc.)
        self.class_dict = {index: name for index, name in enumerate(class_names)}

    def get_bboxes(self):
        # Store all visualization info
        self.vis_datas, self.analysis_datas, self.im_paths = {}, {}, {}

        # Loop through train/valid/test
        for data_type in self.data_types:
            all_bboxes, all_analysis_datas = [], {}
            im_paths = glob(f"{self.root}/{data_type}/images/*")

            for im_path in im_paths:
                bboxes = []
                # Find the label file with same name as image but .txt
                lbl_path = im_path.replace("images", "labels").rsplit(".", 1)[0] + ".txt"
                if not os.path.isfile(lbl_path):
                    continue

                # Read label file (YOLO format)
                meta_data = open(lbl_path).readlines()
                for data in meta_data:
                    parts = data.strip().split()[:5]  # class x y w h
                    cls_name = self.class_dict[int(parts[0])]
                    bboxes.append([cls_name] + [float(x) for x in parts[1:]])
                    # Count how many times each class appears
                    all_analysis_datas[cls_name] = all_analysis_datas.get(cls_name, 0) + 1
                all_bboxes.append(bboxes)

            # Save results for later use
            self.vis_datas[data_type] = all_bboxes
            self.analysis_datas[data_type] = all_analysis_datas
            self.im_paths[data_type] = im_paths

    def plot(self, rows, cols, count, im_path, bboxes):
        # Create subplot
        plt.subplot(rows, cols, count)

        # Open image (RGB or grayscale)
        if self.cmap == "rgb":
            or_im = np.array(Image.open(im_path).convert("RGB"))
        else:
            or_im = np.array(Image.open(im_path).convert("L"))
            or_im = cv2.cvtColor(or_im, cv2.COLOR_GRAY2RGB)

        height, width, _ = or_im.shape

        # Draw bounding boxes
        for bbox in bboxes:
            class_id, x_center, y_center, w, h = bbox

            # Convert YOLO format -> pixel coordinates
            x_min = int((x_center - w / 2) * width)
            y_min = int((y_center - h / 2) * height)
            x_max = int((x_center + w / 2) * width)
            y_max = int((y_center + h / 2) * height)

            # Pick random color for bbox
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            cv2.rectangle(img=or_im, pt1=(x_min, y_min), pt2=(x_max, y_max), color=color, thickness=3)

        # Show the image
        plt.imshow(or_im)
        plt.axis("off")
        plt.title(f"There are {len(bboxes)} object(s)")

        return count + 1

    def vis(self, save_name):
        print(f"{save_name.upper()} Data Visualization in process...\n")
        assert self.cmap in ["rgb", "gray"], "Please choose rgb or gray cmap"

        cols = self.n_ims // self.rows
        count = 1

        plt.figure(figsize=(25, 20))

        # Pick random indices of images to display
        indices = [random.randint(0, len(self.vis_datas[save_name]) - 1) for _ in range(self.n_ims)]

        for index in indices:
            if count == self.n_ims + 1:
                break

            im_path, bboxes = self.im_paths[save_name][index], self.vis_datas[save_name][index]
            count = self.plot(self.rows, cols, count, im_path=im_path, bboxes=bboxes)

        plt.tight_layout()
        plt.show()

    def data_analysis(self, save_name, color):
        print("Data analysis in process...\n")

        width, text_width, text_height = 0.7, 0.05, 2
        cls_names = list(self.analysis_datas[save_name].keys())
        counts = list(self.analysis_datas[save_name].values())

        _, ax = plt.subplots(figsize=(30, 10))
        indices = np.arange(len(counts))

        # Bar chart of class distribution
        ax.bar(indices, counts, width, color=color)
        ax.set_xlabel("Class Names", color="black")
        ax.set(xticks=indices, xticklabels=cls_names)
        ax.set_ylabel("Data Counts", color="black")
        ax.set_title(f"{save_name.upper()} Dataset Class Imbalance Analysis")

        # Show number on top of bars
        for i, v in enumerate(counts):
            ax.text(i - text_width, v + text_height, str(v), color="royalblue")

    def visualization(self):
        [self.vis(save_name) for save_name in self.data_types]

    def analysis(self):
        [self.data_analysis(save_name, color) for (save_name, color) in zip(self.data_types, self.colors)]

# Example usage
root = r"D:\ML PROJECT , Military object identification system\KIIT-MiTA"
vis = Visualization(root=root, data_types=["train", "valid", "test"], n_ims=12, rows=4, cmap="rgb")

# Show dataset analysis
vis.analysis()

# Show sample images with bounding boxes
vis.visualization()
