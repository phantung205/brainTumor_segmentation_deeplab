from src import config
import os
import random
import shutil

random.seed(42)
images = []
image_path = os.path.join(config.path_raw_data,"images")
label_path = os.path.join(config.path_raw_data,"masks")
for name_file in os.listdir(image_path):
    images.append(name_file)

random.shuffle(images)

train_images = images[:int(config.ratio*len(images))]
val_images = images[int(config.ratio*len(images)):]

for split in config.splits:
    os.makedirs(os.path.join(config.data_preprocessed, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(config.data_preprocessed, split, "masks"), exist_ok=True)


for image_train in train_images:
    src_image = os.path.join(image_path,image_train)
    dst_image = os.path.join(config.data_preprocessed,"train","images",image_train)
    shutil.copy(src_image, dst_image)
    src_label = os.path.join(label_path, image_train)
    dst_label = os.path.join(config.data_preprocessed, "train","masks", image_train)
    shutil.copy(src_label, dst_label)


for image_val in val_images:
    src_image = os.path.join(image_path,image_val)
    dst_image = os.path.join(config.data_preprocessed,"val","images",image_val)
    shutil.copy(src_image, dst_image)
    src_label = os.path.join(label_path, image_val)
    dst_label = os.path.join(config.data_preprocessed, "val","masks", image_val)
    shutil.copy(src_label, dst_label)