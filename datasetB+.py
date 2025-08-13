from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import h5py

# Load the image and convert to array
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/B+.jpg'  # Replace with the actual path
image = load_img(image_path, target_size=(128, 128), color_mode='grayscale')
image_array = img_to_array(image) / 255.0  # Normalize the image

# Expand dimensions to match CNN input (batch size of 1)
image_array = np.expand_dims(image_array, axis=0)

# Save the array into an .h5 file
h5_file_path = 'fingerprint_B+_features.h5'
with h5py.File(h5_file_path, 'w') as h5f:
    h5f.create_dataset('fingerprint', data=image_array)

print(f"Features saved in {h5_file_path}")
