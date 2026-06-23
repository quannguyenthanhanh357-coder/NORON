import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

tf.get_logger().setLevel("ERROR")

IMG_HEIGHT = 64
IMG_WIDTH  = 64
BATCH_SIZE = 12
EPOCHS     = 12

TRAIN_DIR  = "train"
TEST_DIR   = "test"
MODEL_PATH = "cnn_color_model.keras"

TRAIN_CLASSES = ["Mau_Do_train", "Mau_Lam7_train", "Mau_Luc_train"]
TEST_CLASSES  = ["Mau_Do_ktra", "Mau_Lam_ktra", "Mau_Luc_ktra"]
DISPLAY_CLASSES = ["Mau_Do", "Mau_XanhLam", "Mau_XanhLuc"]
UNKNOWN_LABEL   = "Khong nhan dien duoc"

MIN_COLOR_RATIO      = 0.20
CONFIDENCE_THRESHOLD = 0.80
RETRAIN              = "--retrain" in sys.argv


def get_color_ratios(hsv):
    valid = cv2.inRange(hsv, (0, 25, 25), (179, 255, 255))
    total = max(hsv.shape[0] * hsv.shape[1], 1)

    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 25, 25), (12, 255, 255)),
        cv2.inRange(hsv, (168, 25, 25), (179, 255, 255)),
    )
    blue = cv2.inRange(hsv, (85, 25, 25), (135, 255, 255))
    green = cv2.inRange(hsv, (30, 25, 25), (98, 255, 255))

    return {
        DISPLAY_CLASSES[0]: np.count_nonzero(cv2.bitwise_and(red, valid)) / total,
        DISPLAY_CLASSES[1]: np.count_nonzero(cv2.bitwise_and(blue, valid)) / total,
        DISPLAY_CLASSES[2]: np.count_nonzero(cv2.bitwise_and(green, valid)) / total,
    }

if not os.path.isfile(MODEL_PATH) or RETRAIN:

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    training_set = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        classes=TRAIN_CLASSES,
        class_mode="categorical"
    )

    test_set = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        classes=TEST_CLASSES,
        class_mode="categorical"
    )

    print("Image Processing Completed")
    print("Building Neural Network")

    cnn = tf.keras.models.Sequential()

    cnn.add(tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=3,
        activation="relu",
        input_shape=[64, 64, 3]
    ))
    cnn.add(tf.keras.layers.MaxPooling2D(pool_size=2, strides=2))
    cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation="relu"))
    cnn.add(tf.keras.layers.MaxPooling2D(pool_size=2, strides=2))
    cnn.add(tf.keras.layers.Flatten())
    cnn.add(tf.keras.layers.Dense(units=32,  activation="relu"))
    cnn.add(tf.keras.layers.Dense(units=64,  activation="relu"))
    cnn.add(tf.keras.layers.Dense(units=128, activation="relu"))
    cnn.add(tf.keras.layers.Dense(units=256, activation="relu"))
    cnn.add(tf.keras.layers.Dense(units=256, activation="relu"))
    cnn.add(tf.keras.layers.Dense(units=3, activation="softmax"))

    cnn.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["categorical_accuracy"]
    )

    print("Training CNN")
    cnn.fit(
        training_set,
        validation_data=test_set,
        epochs=EPOCHS
    )
    cnn.save(MODEL_PATH)

else:
    cnn = tf.keras.models.load_model(MODEL_PATH)

print("\nMoi ban thuc hien:")

while True:
    image_path = input(
        "Nhap duong dan"
        "(Ex: D:\\Noron\\NeuralColor\\data\\image (26).jpg): "
    ).strip().strip('"').strip("'")

    if not os.path.isfile(image_path):
        print("Khong tim thay file anh. Hay nhap lai duong dan.")
        continue

    bgr = cv2.imread(image_path)
    hsv = cv2.cvtColor(
        cv2.resize(bgr, (IMG_WIDTH, IMG_HEIGHT)),
        cv2.COLOR_BGR2HSV,
    )
    color_ratios = get_color_ratios(hsv)

    img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = cnn.predict(img_array, verbose=1)[0]
    idx = int(np.argmax(prediction))
    confidence = float(prediction[idx])
    cnn_label = DISPLAY_CLASSES[idx]

    if confidence < CONFIDENCE_THRESHOLD or color_ratios[cnn_label] < MIN_COLOR_RATIO:
        predicted_class = UNKNOWN_LABEL
    else:
        predicted_class = cnn_label

    img_display = cv2.imread(image_path)
    if img_display is None:
        print("Khong doc duoc anh de hien thi.")
        continue

    h, w = img_display.shape[:2]
    target = 240
    longest = max(h, w)
    if longest < target:
        scale = target / longest
        img_display = cv2.resize(
            img_display,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_NEAREST,
        )
    elif longest > 400:
        scale = 400 / longest
        img_display = cv2.resize(
            img_display,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    h, w = img_display.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    padding = 8
    max_width = w - 2 * padding

    full_text = f"Day la: {predicted_class}"
    font_scale = min(0.6, w / 680)
    while font_scale > 0.35:
        text_w, text_h = cv2.getTextSize(full_text, font, font_scale, thickness)[0]
        if text_w <= max_width:
            lines = [full_text]
            break
        font_scale -= 0.05
    else:
        lines = ["Day la:", predicted_class]
        font_scale = min(0.55, w / 720)
        while font_scale > 0.35:
            sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
            if max(s[0] for s in sizes) <= max_width:
                break
            font_scale -= 0.05

    line_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    line_gap = 4
    bar_h = sum(s[1] for s in line_sizes) + padding * 2 + line_gap * (len(lines) - 1)

    overlay = img_display.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img_display, 0.5, 0, img_display)

    y = padding + line_sizes[0][1]
    for i, line in enumerate(lines):
        if i > 0:
            y += line_sizes[i - 1][1] + line_gap
        cv2.putText(
            img_display, line,
            (padding, y),
            font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )
    cv2.imshow("Anh du doan:", img_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(f"Mau du doan: {predicted_class}")

    tiep_tuc = input("Tiep tuc (Y/N): ").strip().upper()
    if tiep_tuc != "Y":
        print("Xin cam on.")
        break
