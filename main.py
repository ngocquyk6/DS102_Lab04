import numpy as np
import cv2 as cv
import os
from tqdm import tqdm
from svm_soft_margin import SVM
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

BASE_DATA_DIR = os.path.join(os.path.dirname(__file__), "archive", "chest_xray")
LABEL = {
    "NORMAL": -1,
    "PNEUMONIA": 1
}


def format_data(split: str = "train"):
    X = []
    y = []

    for subfolder in os.listdir(os.path.join(BASE_DATA_DIR, split)):
        if subfolder not in LABEL:
            continue

        for image_filename in tqdm(
            os.listdir(os.path.join(BASE_DATA_DIR, split, subfolder)),
            desc=f"{split} - Reading images of label {subfolder}"
        ):
            image = cv.imread(
                os.path.join(BASE_DATA_DIR, split, subfolder, image_filename),
                cv.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            image = cv.resize(image, (512, 512), interpolation=cv.INTER_NEAREST)
            image = image.reshape(-1, )

            X.append(image)
            y.append(LABEL[subfolder])

    X = np.stack(X).astype(np.float32) / 255
    y = np.stack(y)

    return X, y

X_train, y_train = format_data(split="train")
X_dev, y_dev = format_data(split="val")
X_test, y_test = format_data(split="test")

indices = np.random.default_rng(42).permutation(len(y_train))
X_train = X_train[indices]
y_train = y_train[indices]

model = SVM(C = 1, epochs = 5, lr = 0.00001)
model.fit(X_train, y_train)
metrics = model.evaluate(X_test, y_test)

print("\nAssignment 3:")

for metric in metrics:
    print(f"\t{metric}: {metrics[metric]}")

model_library = SGDClassifier(
    loss="hinge",
    alpha=1.0,
    max_iter=5,
    learning_rate="constant",
    eta0=0.00001,
    tol=None,
    shuffle=False
)

model_library.fit(X_train, y_train)

y_hat = model_library.predict(X_test)

metrics_library = {
    "precision": precision_score(y_test, y_hat, zero_division=0),
    "recall": recall_score(y_test, y_hat, zero_division=0),
    "f1": f1_score(y_test, y_hat, zero_division=0)
}

print("\nAssignment 4:")

for metric in metrics_library:
    print(f"\t{metric}: {metrics_library[metric]}")

print("\nComparison of results:")

for metric in metrics:
    print(f"{metric}:")
    print(f"\tAssignment 3: {metrics[metric]:.4f}")
    print(f"\tAssignment 4: {metrics_library[metric]:.4f}")
    print(f"\tDifference: {metrics_library[metric] - metrics[metric]:.4f}")

