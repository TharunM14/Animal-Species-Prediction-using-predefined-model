import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import cv2
import requests
from PIL import Image
import os

# Load pretrained ResNet50 model
model = ResNet50(weights='imagenet')

def predict_animal(image_path):
    """
    Predict animal class from image using ResNet50
    """
    # Load and preprocess image
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    
    # Make prediction
    predictions = model.predict(img_array)
    
    # Decode predictions
    decoded_predictions = decode_predictions(predictions, top=5)[0]
    
    # Filter for animal predictions
    animal_predictions = []
    for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
        # Check if it's an animal (you can expand this list)
        animal_keywords = ['dog', 'cat', 'bird', 'horse', 'elephant', 'lion', 'tiger', 
                          'bear', 'zebra', 'giraffe', 'wolf', 'fox', 'monkey', 'kangaroo',
                          'cow', 'sheep', 'pig', 'chicken', 'duck', 'fish', 'shark',
                          'whale', 'dolphin', 'eagle', 'owl', 'penguin', 'frog', 'snake',
                          'turtle', 'butterfly', 'spider', 'ant', 'bee']
        
        if any(animal in label for animal in animal_keywords):
            animal_predictions.append((label, float(score)))
    
    # Display results
    plt.figure(figsize=(10, 5))
    
    # Show image
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.axis('off')
    plt.title('Input Image')
    
    # Show predictions
    plt.subplot(1, 2, 2)
    if animal_predictions:
        labels = [pred[0] for pred in animal_predictions[:3]]
        scores = [pred[1] for pred in animal_predictions[:3]]
        
        plt.barh(range(len(labels)), scores)
        plt.yticks(range(len(labels)), labels)
        plt.xlabel('Confidence')
        plt.title('Top Animal Predictions')
    else:
        plt.text(0.5, 0.5, 'No animal detected\nin top 5 predictions', 
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return animal_predictions

# Test with your animal images
image_path = r"C:\Users\THARUN MANICKAM\Desktop\Dl\sqirrel.jpg" # Replace with your image path
predictions = predict_animal(image_path)
print("Animal predictions:", predictions)

