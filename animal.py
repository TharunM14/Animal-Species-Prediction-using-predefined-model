import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

IMG_HEIGHT, IMG_WIDTH = 64, 64
MODEL_PATH = r"C:\Users\THARUN MANICKAM\Desktop\Dl\model.keras"
IMAGE_PATH = r"C:\Users\THARUN MANICKAM\Desktop\Dl\sqirrel.jpg"
CLASS_NAMES_PATH =r"C:\Users\THARUN MANICKAM\Desktop\Dl\class_names.npy"  

model = load_model(MODEL_PATH)
print("Model loaded successfully!")

class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True)
print("Class names:", class_names)

img = image.load_img(IMAGE_PATH, target_size=(IMG_HEIGHT, IMG_WIDTH))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)  

pred = model.predict(img_array)
print(pred)
pred_class_index = np.argmax(pred)
print(pred_class_index)
pred_class_name = class_names[pred_class_index]
print(pred_class_name)

print("Predicted class index:", pred_class_index)
print("Predicted class name:", pred_class_name)

plt.imshow(img)
plt.title(f"Predicted: {pred_class_name}")

plt.show()

