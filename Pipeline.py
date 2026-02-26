# 전체 학습 파이프라인 (전처리 -> 모델 학습 -> 평가)
import os
import numpy as np
import pandas as pd
import datetime
from PIL import Image, ExifTags
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import Input, Dense, Concatenate, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import ast
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import tensorflow.keras.backend as K
import tensorflow as tf
THRESHOLDS = {
    'Location': 0.52,  # 큰 변화 없음
    'Light': 0.52,     # 0.6 → 0.52
    'Focus': 0.52,     # 0.6 → 0.52
    'Mood': 0.5        # 0.6 → 0.5
}

def apply_thresholds(y_preds, thresholds):
    return [
        (y_preds[0] > thresholds['Location']).astype(int),
        (y_preds[1] > thresholds['Light']).astype(int),
        (y_preds[2] > thresholds['Focus']).astype(int),
        (y_preds[3] > thresholds['Mood']).astype(int),
    ]
# 1. 수기 EXIF 로드 + 라벨 로드
manual_exif_df = pd.read_csv("manual_exif.csv").set_index("filename")
label_df = pd.read_csv("LabelData.csv").set_index("filename")
# 2. 시간대 추출 함수
exif_tag_map = {v: k for k, v in ExifTags.TAGS.items()}
def get_time_slot(datetime_str):
    try:
        hour = datetime.datetime.strptime(datetime_str, "%Y:%m:%d %H:%M:%S").hour
        if 4 <= hour < 8: return 0
        elif 8 <= hour < 12: return 1
        elif 12 <= hour < 16: return 2
        elif 16 <= hour < 19: return 3
        elif 19 <= hour < 22: return 4
        else: return 5
    except: return 6
# 3. EXIF 추출 함수
def extract_exif(image_path, filename):
    default = {'iso': 100, 'fnumber': 2.8, 'exposure_time': 1/60, 'white_balance': 0, 'flash': 0, 'focal_length': 35.0, 'datetime_original': '2000:01:01 12:00:00'}
    try:
        img = Image.open(image_path)
        exif = {exif_tag_map.get(k): v for k, v in img._getexif().items()} if img._getexif() else {}
        iso = exif.get("ISOSpeedRatings", default['iso'])
        fnumber = exif.get("FNumber", default['fnumber'])
        exposure_time = exif.get("ExposureTime", default['exposure_time'])
        white_balance = exif.get("WhiteBalance", default['white_balance'])
        flash = exif.get("Flash", default['flash'])
        focal_length = exif.get("FocalLength", default['focal_length'])
        dto = exif.get("DateTimeOriginal", default['datetime_original'])
    except:
        row = manual_exif_df.loc[filename] if filename in manual_exif_df.index else default
        iso, fnumber, exposure_time, white_balance, flash, focal_length, dto = row.values
    ts = get_time_slot(dto)
    return [np.log1p(float(iso)), np.log1p(float(fnumber)), np.log1p(float(exposure_time)), int(white_balance), int(flash), float(focal_length), ts]
LOCATION_CLASSES = ['Indoor', 'Outdoor', 'Unknown']
LIGHT_CLASSES = ['Daytime', 'Night', 'Dawn/Dusk', 'Sunny', 'Overcast', 'Artificial Light', 'Low Light', 'Shadow', 'Unknown']
FOCUS_CLASSES = ['Person', 'Space', 'Crowd', 'Pet', 'Insect', 'Food', 'Product', 'Landscape', 'Architecture', 'Artwork', 'Macro', 'Unknown']
MOOD_CLASSES = ['Warm', 'Cold', 'Dreamy', 'Dark', 'Lively', 'Glare', 'Unknown']
def to_one_hot(label_str, class_list):
    labels = [l.strip() for l in label_str.split(',')]
    return [1 if cls in labels else 0 for cls in class_list]
def load_data():
    image_dirs = ['inside', 'outside', 'augmented']
    x_img_paths, x_exif, y_loc, y_light, y_focus, y_mood = [], [], [], [], [], []

    for d in image_dirs:
        for fname in os.listdir(d):
            if fname not in label_df.index: continue
            path = os.path.join(d, fname)
            x_img_paths.append(path)
            x_exif.append(extract_exif(path, fname))

            row = label_df.loc[fname]
            y_loc.append(to_one_hot(row['Location'], LOCATION_CLASSES))
            y_light.append(to_one_hot(row['Light'], LIGHT_CLASSES))
            y_focus.append(to_one_hot(row['Focus'], FOCUS_CLASSES))
            y_mood.append(to_one_hot(row['Mood'], MOOD_CLASSES))

    return x_img_paths, np.array(x_exif), np.array(y_loc), np.array(y_light), np.array(y_focus), np.array(y_mood)
# 5. 데이터 로딩
x_img_paths, x_exif_raw, y_loc, y_light, y_focus, y_mood = load_data()
x_exif = MinMaxScaler().fit_transform(x_exif_raw)
# 6. 이미지 전처리 함수
def preprocess_image(img_path):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
    img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    return img

x_img = np.array([preprocess_image(p) for p in x_img_paths])
# 7. 학습/검증 분할
(x_img_train, x_img_val,
 x_exif_train, x_exif_val,
 y_loc_train, y_loc_val,
 y_light_train, y_light_val,
 y_focus_train, y_focus_val,
 y_mood_train, y_mood_val) = train_test_split(x_img, x_exif, y_loc, y_light, y_focus, y_mood, test_size=0.2, random_state=42)
 from sklearn.utils.class_weight import compute_class_weight
import numpy as np

def get_class_weights(y, class_names):
    class_weights = {}
    for i, cls in enumerate(class_names):
        y_cls = y[:, i]
        unique = np.unique(y_cls)
        if set([0, 1]).issubset(set(unique)):
            weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=y_cls)
            class_weights[i] = {0: weights[0], 1: weights[1]}
        elif np.array_equal(unique, [0]):
            class_weights[i] = {0: 1.0, 1: 1.0}
        elif np.array_equal(unique, [1]):
            class_weights[i] = {0: 1.0, 1: 1.0}
        else:
            class_weights[i] = {0: 1.0, 1: 1.0}

    # 💡 여기서 디버깅 출력
    for i in range(len(class_names)):
        print(f"[DEBUG] {class_names[i]} → {class_weights.get(i)}")

    return class_weights

def get_weighted_loss(class_weights):
    def weighted_loss(y_true, y_pred):
        loss = 0
        for i in range(y_pred.shape[1]):
            if i not in class_weights:
                continue  # 존재하지 않는 클래스 인덱스는 skip
            weight_0 = class_weights[i][0]
            weight_1 = class_weights[i][1]
            loss += - (weight_1 * y_true[:, i] * K.log(y_pred[:, i] + K.epsilon()) +
                       weight_0 * (1 - y_true[:, i]) * K.log(1 - y_pred[:, i] + K.epsilon()))
        return loss
    return weighted_loss
def build_model():
    img_in = Input(shape=(224, 224, 3))
    exif_in = Input(shape=(7,))
    base = MobileNetV3Small(include_top=False, pooling='avg', input_shape=(224, 224, 3), weights='imagenet')
    base.trainable = False
    img_feat = base(img_in)
    exif_feat = Dense(20, activation='relu')(exif_in)
    x = Concatenate()([img_feat, exif_feat])
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    return Model([img_in, exif_in], [
        Dense(3, activation='sigmoid', name='Location')(x),
        Dense(9, activation='sigmoid', name='Light')(x),
        Dense(12, activation='sigmoid', name='Focus')(x),
        Dense(7, activation='sigmoid', name='Mood')(x),
    ])

model = build_model()

loc_weights = get_class_weights(y_loc_train, LOCATION_CLASSES)
light_weights = get_class_weights(y_light_train, LIGHT_CLASSES)
focus_weights = get_class_weights(y_focus_train, FOCUS_CLASSES)
mood_weights = get_class_weights(y_mood_train, MOOD_CLASSES)

model.compile(
    optimizer='adam',
    loss={
        'Location': get_weighted_loss(loc_weights),
        'Light': get_weighted_loss(light_weights),
        'Focus': get_weighted_loss(focus_weights),
        'Mood': get_weighted_loss(mood_weights),
    },
    loss_weights={'Location': 1.0, 'Light': 1.0, 'Focus': 1.0, 'Mood': 1.0},
    metrics={
        'Location': [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")],
        'Light':    [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")],
        'Focus':    [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")],
        'Mood':     [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")],
    }
)

# 9. 학습
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ReduceLROnPlateau(patience=3, factor=0.5)
]
history = model.fit(
    [x_img_train, x_exif_train],
    [y_loc_train, y_light_train, y_focus_train, y_mood_train],
    validation_data=([x_img_val, x_exif_val], [y_loc_val, y_light_val, y_focus_val, y_mood_val]),
    epochs=30,
    callbacks=callbacks,
    verbose=2  # ← 이걸 명시적으로 추가
)

THRESHOLDS_PER_CLASS = {
    'Location': [
        0.56,  # Indoor
        0.45,  # Outdoor
        0.65   # Unknown
    ],
    'Light': [
        0.50,  # Daytime
        0.53,  # Night
        0.50,  # Dawn/Dusk
        0.66,  # Sunny
        0.54,  # Overcast
        0.53,  # Artificial Light
        0.67,  # Low Light
        0.80,  # Shadow
        0.60   # Unknown
    ],
    'Focus': [
        0.54,  # Person
        0.42,  # Space
        0.62,  # Crowd
        0.70,  # Pet
        0.70,  # Insect
        0.56,  # Food
        0.54,  # Product
        0.45,  # Landscape
        0.62,  # Architecture
        0.52,  # Artwork
        0.62,  # Macro
        0.50   # Unknown
    ],
    'Mood': [
        0.48,  # Warm
        0.52,  # Cold
        0.52,  # Dreamy
        0.52,  # Dark
        0.50,  # Lively
        0.65,  # Glare
        0.56   # Unknown
    ]
}

# 10. 평가
# 예측
y_preds = model.predict([x_img_val, x_exif_val])

# 평가 함수
def eval_report_per_class(y_true, y_pred, label_name):
    thresholds = np.array(THRESHOLDS_PER_CLASS[label_name])
    y_pred_bin = (y_pred > thresholds).astype(int)
    return {
        'accuracy': accuracy_score(y_true, y_pred_bin),
        'precision': precision_score(y_true, y_pred_bin, average='macro', zero_division=0),
        'recall': recall_score(y_true, y_pred_bin, average='macro', zero_division=0),
        'f1_score': f1_score(y_true, y_pred_bin, average='macro', zero_division=0)
    }


# 평가
results = {
    'Location': eval_report_per_class(y_loc_val, y_preds[0], 'Location'),
    'Light': eval_report_per_class(y_light_val, y_preds[1], 'Light'),
    'Focus': eval_report_per_class(y_focus_val, y_preds[2], 'Focus'),
    'Mood': eval_report_per_class(y_mood_val, y_preds[3], 'Mood')
}


# 출력
for label, metrics in results.items():
    print(f"\n📊 {label} Evaluation")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
from sklearn.metrics import multilabel_confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def plot_confusion_per_class(y_true, y_pred, class_names, label):
    thresholds = np.array(THRESHOLDS_PER_CLASS[label])
    cm = multilabel_confusion_matrix(y_true, (y_pred > thresholds))
    for i, class_name in enumerate(class_names):
        plt.figure(figsize=(3, 3))
        sns.heatmap(cm[i], annot=True, fmt='d', cmap='Blues',
                    xticklabels=['0','1'], yticklabels=['0','1'])
        plt.title(f"{label} - {class_name}")
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.show()
plot_confusion_per_class(y_loc_val, y_preds[0], LOCATION_CLASSES, 'Location')
plot_confusion_per_class(y_light_val, y_preds[1], LIGHT_CLASSES, 'Light')
plot_confusion_per_class(y_focus_val, y_preds[2], FOCUS_CLASSES, 'Focus')
plot_confusion_per_class(y_mood_val, y_preds[3], MOOD_CLASSES, 'Mood')

for name, p in zip(['Location', 'Light', 'Focus', 'Mood'], y_preds):
    print(f"🔍 {name}")
    print(" - shape:", p.shape)
    print(" - min:", np.min(p))
    print(" - max:", np.max(p))
    print(" - mean:", np.mean(p))
    print(" - std:", np.std(p))
    print(" - > 0.5 비율:", np.mean(p > 0.5))
    print()
from sklearn.metrics import classification_report

def report_by_class_thresholded(y_true, y_pred, class_names, label):
    thresholds = np.array(THRESHOLDS_PER_CLASS[label])
    y_pred_bin = (y_pred > thresholds).astype(int)
    print(f"\n📊 {label} - Classification Report")
    print(classification_report(y_true, y_pred_bin, target_names=class_names, zero_division=0))
report_by_class_thresholded(y_loc_val, y_preds[0], LOCATION_CLASSES, 'Location')
report_by_class_thresholded(y_light_val, y_preds[1], LIGHT_CLASSES, 'Light')
report_by_class_thresholded(y_focus_val, y_preds[2], FOCUS_CLASSES, 'Focus')
report_by_class_thresholded(y_mood_val, y_preds[3], MOOD_CLASSES, 'Mood')
def evaluate_model_efficiency(model, sample_input, save_path='model.keras'):
    import os
    import time
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    result = {}

    # ✅ 1. Model size
    model.save(save_path)
    model_size_mb = os.path.getsize(save_path) / (1024 * 1024)
    result['Model Size (MB)'] = round(model_size_mb, 2)

    # ✅ 2. FLOPs
    input_specs = [
        tf.TensorSpec(shape=sample_input[0].shape, dtype=tf.float32),
        tf.TensorSpec(shape=sample_input[1].shape, dtype=tf.float32)
    ]

    @tf.function(input_signature=input_specs)
    def model_fn(image, exif):
        return model([image, exif])

    concrete_func = model_fn.get_concrete_function()
    frozen_func = convert_variables_to_constants_v2(concrete_func)

    flops = tf.compat.v1.profiler.profile(
        graph=frozen_func.graph,
        run_meta=tf.compat.v1.RunMetadata(),
        options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
    )
    result['FLOPs'] = flops.total_float_ops

    # ✅ 3. Latency
    start = time.perf_counter()
    _ = model.predict(sample_input, verbose=0)
    end = time.perf_counter()
    result['Latency (ms)'] = round((end - start) * 1000, 2)

    return result

import numpy as np

# 이미지 입력
# 샘플 입력
sample_image = np.random.rand(1, 224, 224, 3).astype(np.float32)
sample_exif  = np.random.rand(1, 7).astype(np.float32)
sample_input = [sample_image, sample_exif]

# 평가
efficiency = evaluate_model_efficiency(model, sample_input)

for k, v in efficiency.items():
    print(f"{k}: {v}")
