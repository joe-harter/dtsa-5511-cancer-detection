import pandas as pd
import os
from PIL import Image
from common import DATA_DIR

# Helpful python script to turn the train and test filenames into a csv for easier sampling and testing
# Crawl all TIF files in the data/train directory and add them to a csv file
for directory_name in ["train", "test"]:
    file_paths = []

    for dirname, _, filenames in os.walk(f"data/{directory_name}"):
        for filename in filenames:
            if filename.endswith(".tif"):
                file_paths.append(filename)

    # Create a DataFrame from the file paths
    df = pd.DataFrame(file_paths, columns=["filename"])
    # Save the DataFrame to a CSV file
    df.to_csv(f"data/{directory_name}_filenames.csv", index=False)

# Now load the labels (train_labels.csv) and move all files with a 0 to a class_0 directory
# All files with a 1 to class_1 directory

# make data directories needed for other files
os.makedirs(f"{DATA_DIR}train/class_0", exist_ok=True)
os.makedirs(f"{DATA_DIR}train/class_1", exist_ok=True)
os.makedirs(f"{DATA_DIR}model_accuracy", exist_ok=True)
os.makedirs(f"{DATA_DIR}model_diagrams", exist_ok=True)
os.makedirs(f"{DATA_DIR}model_saves", exist_ok=True)
os.makedirs(f"{DATA_DIR}submissions", exist_ok=True)

labels = pd.read_csv("data/train_labels.csv")
for i, row in labels.iterrows():
    # For each file open and convert to BMP and save to proper class based on label
    with Image.open(f"data/train/{row['id']}.tif") as img:
        img.convert("RGB").save(f"data/train/class_{row['label']}/{row['id']}.bmp")

# Convert test data files to bmps as well
for filename in os.listdir("data/test"):
    if filename.endswith(".tif"):
        with Image.open(f"data/test/{filename}") as img:
            img.convert("RGB").save(f"data/test/{filename[:-4]}.bmp")

# Now we have a directory structure that works with image_dataset_from_directory
