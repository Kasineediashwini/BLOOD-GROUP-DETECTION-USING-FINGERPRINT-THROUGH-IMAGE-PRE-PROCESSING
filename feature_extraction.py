import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image
import numpy as np
import h5py

# Pre-stored feature files and their corresponding blood groups
FEATURE_FILES = {
    'fingerprint_B+_features.h5': 'B+',
    'fingerprint_B-_features.h5': 'B-',
    'fingerprint_A+_features.h5': 'A+',
    'fingerprint_A-_features.h5': 'A-',
    'fingerprint_AB+_features.h5': 'AB+',
    'fingerprint_AB-_features.h5': 'AB-',
    'fingerprint_O+_features.h5': 'O+',
    'fingerprint_O-_features.h5': 'O-'
}

# Function to extract features from uploaded image
def extract_features(image_path):
    image = Image.open(image_path).convert('L')  # Convert to grayscale
    image = image.resize((128, 128))  # Resize to 128x128
    image_array = np.array(image) / 255.0  # Normalize pixel values
    image_array = np.expand_dims(image_array, axis=(0, -1))  # Expand dimensions
    return image_array

# Function to load stored features from an .h5 file
def load_features(h5_file_path):
    with h5py.File(h5_file_path, 'r') as h5f:
        return h5f['fingerprint'][:]

# Function to compare features and predict blood group
def predict_blood_group(uploaded_features):
    for file, blood_group in FEATURE_FILES.items():
        if os.path.exists(file):
            stored_features = load_features(file)
            # Compare features using Mean Squared Error (MSE)
            mse = np.mean((uploaded_features - stored_features) ** 2)
            if mse < 0.01:  # Threshold for similarity
                return blood_group
    return "Unknown"

# Function to handle file upload and prediction
def upload_and_predict():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if not file_path:
        return
    
    try:
        # Extract features from uploaded image
        uploaded_features = extract_features(file_path)
        
        # Predict blood group
        result = predict_blood_group(uploaded_features)
        
        # Show the result
        messagebox.showinfo("Prediction Result", f"Predicted Blood Group: {result}")
    
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {str(e)}")

# Create GUI
root = tk.Tk()
root.title("Blood Group Prediction")

# Create upload button
upload_button = tk.Button(root, text="Upload Thumb Image", command=upload_and_predict)
upload_button.pack(pady=20)

# Run the GUI loop
root.mainloop()
