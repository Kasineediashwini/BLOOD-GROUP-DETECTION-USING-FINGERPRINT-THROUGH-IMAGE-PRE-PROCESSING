import os
import random
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image
import numpy as np
import h5py
from skimage.metrics import structural_similarity as ssim
from deep_translator import GoogleTranslator
import PySimpleGUI as sg

# Initialize Excel File
EXCEL_FILE = 'blood_group_details.xlsx'

# Ensure Excel sheet exists
try:
    df = pd.read_excel(EXCEL_FILE)
except FileNotFoundError:
    df = pd.DataFrame(columns=['Name', 'Age', 'Gender', 'Blood Group', 'Image Path'])
    df.to_excel(EXCEL_FILE, index=False)

# Supported languages
LANGUAGES = {"English": "en", "Spanish": "es", "French": "fr", "Hindi": "hi", "German": "de", "Telugu": "te"}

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
def predict_blood_group(image_path):
    uploaded_features = extract_features(image_path)
    best_match = None
    best_score = float('inf')  # Initialize with a high value for MSE
    
    for file, blood_group in FEATURE_FILES.items():
        if os.path.exists(file):
            stored_features = load_features(file)
            
            # Compute Mean Squared Error (MSE)
            mse = np.mean((uploaded_features - stored_features) ** 2)
            
            # Compute Structural Similarity Index (SSIM)
            uploaded_features_2d = np.squeeze(uploaded_features)  # Remove batch and channel dimensions
            stored_features_2d = np.squeeze(stored_features)
            similarity = ssim(uploaded_features_2d, stored_features_2d, data_range=1.0)
            
            # Use a combined metric (MSE and SSIM) for better accuracy
            combined_score = mse * (1 - similarity)
            
            if combined_score < best_score:  # Find the best match
                best_score = combined_score
                best_match = blood_group
    
    return best_match if best_score < 0.01 else "Unknown"  # Adjust threshold as needed

# Function to translate text
def translate_text(text, dest_language):
    try:
        return GoogleTranslator(source='auto', target=dest_language).translate(text)
    except Exception as e:
        return f"Translation error: {e}"

# Function to display help instructions
def show_help():
    help_text = (
        "Instructions:\n"
        "1. Select your preferred language.\n"
        "2. Start by typing 'Hi' or 'Hello' in the chat.\n"
        "3. Follow the bot's prompts and provide Name, Age, and Gender.\n"
        "4. Upload a valid thumb image to detect your blood group.\n"
        "5. Ensure all inputs are correct before proceeding."
    )
    sg.popup("Help Instructions", help_text, title="Help", font=("Helvetica", 12))

# Chatbot GUI
def chatbot_gui():
    sg.theme("LightBlue")

    layout = [
        [sg.Text("Blood Group Detection Assistant", font=("Helvetica", 18), text_color="white", background_color="blue", justification="center", expand_x=True)],
        [sg.Combo(list(LANGUAGES.keys()), default_value="English", key="Language", readonly=True, enable_events=True)],
        [sg.Multiline("Bot: Hi! Welcome to the Blood Group Detection Assistant.\n", size=(60, 15), font=("Helvetica", 12), text_color="black", disabled=True, autoscroll=True, key="Chat")],
        [sg.InputText(key="UserInput", size=(50, 1)), sg.Button("Send", button_color=("white", "green")), sg.Button("Help", button_color=("white", "blue"))],
        [sg.Text("Upload your thumb image:", font=("Helvetica", 12)), sg.InputText(visible=False, enable_events=True, key="ImagePath"), sg.FileBrowse("Upload Image", file_types=(("Image Files", "*.png;*.jpg;*.jpeg"),))],
        [sg.Text("Details Summary:", font=("Helvetica", 14), text_color="blue")],
        [sg.Text("Name: \n", size=(50, 1), key="NameDetail")],
        [sg.Text("Age: \n", size=(50, 1), key="AgeDetail")],
        [sg.Text("Gender: \n", size=(50, 1), key="GenderDetail")],
        [sg.Text("Blood Group: \n", size=(50, 1), key="BloodGroupDetail")]
    ]

    window = sg.Window("Blood Group Detection Assistant", layout, finalize=True, size=(1280, 720), resizable=True)

    user_data = {}
    state = "greeting"
    current_language = "en"

    while True:
        event, values = window.read()

        if event == sg.WINDOW_CLOSED:
            break

        # Language Selection
        if event == "Language":
            selected_language = values["Language"]
            current_language = LANGUAGES[selected_language]
            chat_history = window["Chat"].get()
            bot_message = f"Language switched to {selected_language}."
            translated_message = translate_text(bot_message, current_language)
            window["Chat"].update(f"{chat_history}Bot: {translated_message}\n")

        # Help Instructions
        if event == "Help":
            show_help()

        # Handle User Input
        if event == "Send":
            user_message = values.get("UserInput").strip()
            window["UserInput"].update("")
            if not user_message:
                continue

            translated_input = translate_text(user_message, "en")
            chat_history = window["Chat"].get()

            if state == "greeting":
                response = "Nice to meet you! Can you please tell me your name?"
                state = "ask_name"
            elif state == "ask_name":
                user_data["Name"] = translated_input
                window["NameDetail"].update(f"Name: {translated_input}")
                response = "Great! How old are you?"
                state = "ask_age"
            elif state == "ask_age":
                if not translated_input.isdigit():
                    response = "Please enter a valid age."
                else:
                    user_data["Age"] = translated_input
                    window["AgeDetail"].update(f"Age: {translated_input}")
                    response = "Thank you! What is your gender (Male/Female/Other)?"
                    state = "ask_gender"
            elif state == "ask_gender":
                if translated_input.lower() not in ["male", "female", "other"]:
                    response = "Please enter a valid gender."
                else:
                    user_data["Gender"] = translated_input.capitalize()
                    window["GenderDetail"].update(f"Gender: {user_data['Gender']}")
                    response = "Please upload your thumb image using the 'Upload Image' button."
                    state = "upload_image"

            bot_response = translate_text(response, current_language)
            window["Chat"].update(f"{chat_history}\nYou: {user_message}\nBot: {bot_response}\n")

        # Handle Image Upload
        if event == "ImagePath":
            image_path = values["ImagePath"]
            if os.path.exists(image_path):
                blood_group = predict_blood_group(image_path)
                user_data["Blood Group"] = blood_group
                window["BloodGroupDetail"].update(f"Blood Group: {blood_group}")
                window["Chat"].update(f"{window['Chat'].get()}Bot: Blood group detected as '{blood_group}'.\n")

                # Save to Excel
                new_row = {
                    "Name": user_data.get("Name", ""),
                    "Age": user_data.get("Age", ""),
                    "Gender": user_data.get("Gender", ""),
                    "Blood Group": blood_group,
                    "Image Path": image_path
                }
                df.loc[len(df)] = new_row
                df.to_excel(EXCEL_FILE, index=False)

    window.close()

if __name__ == "__main__":
    chatbot_gui()
