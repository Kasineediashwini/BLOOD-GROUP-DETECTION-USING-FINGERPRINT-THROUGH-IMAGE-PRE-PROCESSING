from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import h5py

# Function to extract features from image and save to .h5 file
def extract_and_save_features(image_path, h5_file_path):
    # Load the image, resize to 128x128, and convert to grayscale
    image = load_img(image_path, target_size=(128, 128), color_mode='grayscale')
    image_array = img_to_array(image) / 255.0  # Normalize the image
    
    # Expand dimensions to match CNN input (batch size of 1)
    image_array = np.expand_dims(image_array, axis=0)
    
    # Save the extracted features to an .h5 file
    with h5py.File(h5_file_path, 'w') as h5f:
        h5f.create_dataset('fingerprint', data=image_array)
    
    print(f"Features extracted and saved in {h5_file_path}")

# Path to the image and output .h5 file
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/A+.jpg'  # Replace with the path to your image (e.g., A+.jpg)
h5_file_path = 'fingerprint_A+_features.h5'

# Call the function to extract and save features
extract_and_save_features(image_path, h5_file_path)
