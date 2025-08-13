from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import h5py

# Load the image and convert to array
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-1.jpg'# Replace with the actual path of your image
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-2.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-3.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-4.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-5.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-6.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-7.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-8.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-9.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-10.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-11.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-12.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-13.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-14.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-15.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-16.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-17.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-18.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-19.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-20.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-21.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-22.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-23.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-24.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-25.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-26.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-27.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-28.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-29.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-30.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-31.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-32.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-33.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-34.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-35.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-36.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-37.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-38.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-39.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-40.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-41.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-42.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-43.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-44.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-45.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-46.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-47.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-48.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-49.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-50.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-51.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-52.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-53.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-54.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-55.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-56.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-57.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-58.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-59.jpg'
image_path = 'C:/Users/Rishitha.G/OneDrive/Desktop/bloodgroup cnn/dataset/A-/img-60.jpg'

image = load_img(image_path, target_size=(128, 128), color_mode='grayscale')
image_array = img_to_array(image) / 255.0  # Normalize the image

# Expand dimensions to match CNN input (batch size of 1)
image_array = np.expand_dims(image_array, axis=0)

# Save the array into an .h5 file
h5_file_path = 'fingerprint_A-_features.h5'
with h5py.File(h5_file_path, 'w') as h5f:
    h5f.create_dataset('fingerprint', data=image_array)

print(f"Features saved in {h5_file_path}")
