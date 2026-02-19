
import os
import random
import re
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from scipy.stats import skew
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
import plotly.express as px
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential, clone_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, classification_report
from tensorflow.keras.applications import EfficientNetB0


non_demented, very_mild_demented, mild_demented, moderate_demented = [], [], [], []

folders = {
    "Non Demented": non_demented,
    "Very mild Dementia": very_mild_demented,
    "Mild Dementia": mild_demented,
    "Moderate Dementia": moderate_demented
}

base_path = "D:\\Alzheimer\\Dataset\\ImagesOASIS\\"

for folder_name, lst in folders.items():
    for root, _, files in os.walk(os.path.join(base_path, folder_name)):
        for f in files:
            lst.append(os.path.join(root, f))


def display_images_with_text(file_paths, category_name, endings=['150', '151', '152']):
    plt.figure(figsize=(15, 5))
    plt.suptitle(f"Images from {category_name}", fontsize=16)
    for ending in endings:
        matching_files = [img for img in file_paths if img.endswith(ending + '.jpg')]
        for i in range(min(3, len(matching_files))):
            img = Image.open(matching_files[i])
            plt.subplot(1, 3, i + 1)
            plt.imshow(img)
            plt.axis('off')
            plt.text(0, -10, f"{category_name.split()[0]} {i + 1}",
                     color='white', fontsize=12, weight='bold',
                     ha='left', va='bottom', bbox=dict(facecolor='black', alpha=0.7))
    plt.show()

display_images_with_text(non_demented, "Non Demented")
display_images_with_text(very_mild_demented, "Very Mild Demented")
display_images_with_text(mild_demented, "Mild Demented")
display_images_with_text(moderate_demented, "Moderate Demented")

def get_info_from_filename(filename):
    pattern = re.compile('OAS1_(\d+)_MR(\d+)_mpr-(\d+)_(\d+).jpg')
    match = pattern.match(filename)
    return match.groups()

def create_ref_df(dataset_path):
    paths, labels, patient_ids, mr_ids, scan_ids, layer_ids = [], [], [], [], [], []
    for folder in os.listdir(dataset_path):
        for file in os.listdir(os.path.join(dataset_path, folder)):
            patient_id, mr_id, scan_id, layer_id = get_info_from_filename(file)
            paths.append(os.path.join(dataset_path, folder, file))
            labels.append(folder)
            patient_ids.append(patient_id)
            mr_ids.append(mr_id)
            scan_ids.append(scan_id)
            layer_ids.append(layer_id)
    ref_df = pd.DataFrame({
        'path': paths, 'label': labels,
        'patient_id': patient_ids, 'mr_id': mr_ids,
        'scan_id': scan_ids, 'layer_id': layer_ids
    })
    ref_df = ref_df.astype({
        'path': 'string', 'label': 'string',
        'patient_id': 'int64', 'mr_id': 'int64',
        'scan_id': 'int64', 'layer_id': 'int64'
    })
    return ref_df

ref_df = create_ref_df('D:\\Alzheimer\\Dataset\\Extracting Variables')


def load_images(ref_df):
    images, labels, paths = [], [], []
    for idx, row in tqdm(ref_df.iterrows(), total=ref_df.shape[0]):
        images.append(np.array(Image.open(row['path']).convert('L')))
        labels.append(row['label'])
        paths.append(row['path'])
    return images, labels, paths

images, labels, paths = load_images(ref_df)

def get_image_stats(images, labels, paths):
    means, stds, widths, heights, skewnesses = [], [], [], [], []
    for img in tqdm(images):
        means.append(np.mean(img))
        stds.append(np.std(img))
        widths.append(img.shape[0])
        heights.append(img.shape[1])
        image_hist = np.histogram(img.flatten())[0]
        skewnesses.append(skew(image_hist))
    df = pd.DataFrame({
        'mean': means, 'std': stds, 'width': widths, 'height': heights, 'skew': skewnesses,
        'label': labels, 'path': paths
    })
    return df

image_stats = get_image_stats(images, labels, paths)

random.seed(42)
def split_and_balance(lst, test_size=0.2, target_train=5000, target_test=640):
    train, test = train_test_split(lst, test_size=test_size, random_state=42)
    if len(train) < target_train:
        train = random.choices(train, k=target_train)
    else:
        train = random.sample(train, k=target_train)
    if len(test) > target_test:
        test = random.sample(test, k=target_test)
    return train, test

non_demented_train, non_demented_test = split_and_balance(non_demented)
very_mild_demented_train, very_mild_demented_test = split_and_balance(very_mild_demented)
mild_demented_train, mild_demented_test = split_and_balance(mild_demented)
moderate_demented_train, moderate_demented_test = split_and_balance(moderate_demented)

encoder = OneHotEncoder()
encoder.fit([[0],[1],[2],[3]])

def prepare_data(paths_list, label_val):
    data, labels = [], []
    for path in paths_list:
        img = Image.open(path).resize((128,128))
        img = np.array(img)
        if img.shape == (128,128,3):
            data.append(img)
            labels.append(encoder.transform([[label_val]]).toarray())
    return data, labels

x_data, y_data = [], []
for idx, lst in enumerate([non_demented_train, very_mild_demented_train, mild_demented_train, moderate_demented_train]):
    d, l = prepare_data(lst, idx)
    x_data.extend(d)
    y_data.extend(l)

x_data = np.array(x_data) / 255.0
y_data = np.array(y_data).reshape(len(y_data),4)

x_train, x_val, y_train, y_val = train_test_split(x_data, y_data, test_size=0.2, random_state=42)

x_test_list = [non_demented_test, very_mild_demented_test, mild_demented_test, moderate_demented_test]
y_test_list = [0,1,2,3]

x_test, y_test = [], []
for idx, lst in enumerate(x_test_list):
    d, l = prepare_data(lst, y_test_list[idx])
    x_test.extend(d)
    y_test.extend(l)

x_test = np.array(x_test)/255.0
y_test = np.array(y_test).reshape(len(y_test),4)

base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(128,128,3))
for layer in base_model.layers[:-20]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.4)(x)
output = Dense(4, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer=Adam(0.0001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
y_train_int = np.argmax(y_train, axis=1)
y_val_int = np.argmax(y_val, axis=1)
y_test_int = np.argmax(y_test, axis=1)

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(x_train, y_train_int,
                    validation_data=(x_val, y_val_int),
                    epochs=20, batch_size=32, callbacks=[early_stop])


loss, acc = model.evaluate(x_test, y_test_int)
print("Test Accuracy:", acc)

y_pred = np.argmax(model.predict(x_test), axis=1)
print(classification_report(y_test_int, y_pred))
cm = confusion_matrix(y_test_int, y_pred)
plt.figure(figsize=(8,6))
plt.imshow(cm, cmap='Blues', norm=LogNorm())
plt.colorbar()
plt.title("Confusion Matrix")
plt.show()

y_probs = model.predict(x_test)
roc_auc = roc_auc_score(y_test, y_probs, multi_class='ovr')
print("ROC-AUC:", roc_auc)
