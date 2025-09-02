import tensorflow as tf
import numpy as np
import requests
import streamlit as st
from transformers import BlipProcessor, TFBlipForConditionalGeneration
from PIL import Image
from bs4 import BeautifulSoup
import cv2

# Load Image Captioning Model
def load_captioning_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    model = TFBlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
    return processor, model

# Detect faces or characters in the image using OpenCV (Haar Cascade)
def detect_characters_in_image(image_path):
    # Load pre-trained OpenCV face detector (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Read the image using OpenCV
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    return len(faces)

# Generate Caption from Image (with character search focus)
def generate_caption(image_path, processor, model):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(images=image, return_tensors="tf")

    # Run the model
    outputs = model.generate(**inputs)

    # Decode the output and return the caption
    caption = processor.decode(outputs[0], skip_special_tokens=True)
    return caption

# Web Search using SerpAPI for character-based stories
def serpapi_text_search(api_key, query):
    search_url = "https://serpapi.com/search"
    # Refine the search query to focus on classic English literature stories related to characters
    refined_query = f'{query} English literature character story'
    params = {
        'q': refined_query,
        'engine': 'google',
        'api_key': api_key
    }
    response = requests.get(search_url, params=params)
    results = response.json()
    links = [item['link'] for item in results.get('organic_results', [])]
    return links

# Extract Story Information from a Webpage
def extract_text_from_url(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')
    title = soup.find('h1').get_text() if soup.find('h1') else "Unknown Title"
    author = "Unknown Author"
    for tag in ['span', 'p', 'div']:
        author_tag = soup.find(tag, class_=lambda x: x and 'author' in x.lower())
        if author_tag:
            author = author_tag.get_text().strip()
            break
    return title, author

# Identify Story from Web Search
def identify_story_from_web(image_path, api_key):
    # Detect characters in the image
    characters_detected = detect_characters_in_image(image_path)

    if characters_detected > 0:
        processor, caption_model = load_captioning_model()
        caption = generate_caption(image_path, processor, caption_model)

        st.write(f"**Generated Caption:** _{caption}_")

        # Search for stories related to the character(s)
        search_links = serpapi_text_search(api_key, caption)
        results = []
        for link in search_links[:5]:  # Limit to first 5 search results
            try:
                title, author = extract_text_from_url(link)
                results.append({"title": title, "author": author, "source": link})
            except Exception as e:
                print(f"Skipping {link}: {e}")
        return results
    else:
        st.write("**No characters detected in the image.**")
        return []

# Streamlit Web App
def main():
    st.set_page_config(page_title="Story Finder", page_icon="📖", layout="wide")

    # Add futuristic design using markdown
    st.markdown(
        """
        <style>
            body {
                background-color: #121212;
                color: white;
                font-family: 'Roboto', sans-serif;
                padding: 0;
                margin: 0;
            }
            .title {
                font-size: 50px;
                font-weight: bold;
                text-align: center;
                color: #00ff9d;
                text-shadow: 2px 2px 5px rgba(0, 255, 157, 0.7);
                margin-top: 50px;
            }
            .subheader {
                font-size: 30px;
                font-weight: bold;
                text-align: center;
                color: #ff477e;
                margin-top: 20px;
                text-shadow: 2px 2px 5px rgba(255, 71, 126, 0.7);
            }
            .content-box {
                background-color: #222;
                padding: 20px;
                border-radius: 15px;
                box-shadow: 0px 0px 10px rgba(0, 255, 157, 0.5);
                margin-top: 30px;
            }
            .button {
                background-color: #ff477e;
                border-radius: 5px;
                color: white;
                padding: 10px 20px;
                font-size: 18px;
                font-weight: bold;
                cursor: pointer;
                border: none;
                transition: 0.3s;
            }
            .button:hover {
                background-color: #00ff9d;
                box-shadow: 0 0 15px rgba(0, 255, 157, 0.7);
                transform: scale(1.05);
            }
            .description {
                font-size: 18px;
                text-align: center;
                color: #bbb;
            }
            .story-card {
                background-color: #333;
                border-radius: 10px;
                padding: 15px;
                margin: 15px 0;
                box-shadow: 0 4px 8px rgba(255, 71, 126, 0.3);
            }
            .story-title {
                color: #00ff9d;
                font-size: 20px;
                font-weight: bold;
            }
            .story-author {
                color: #ff477e;
                font-size: 16px;
            }
            .story-link {
                color: #ff477e;
                text-decoration: none;
                font-size: 14px;
            }
        </style>
        """, unsafe_allow_html=True
    )

    # Header section
    st.markdown("<div class='title'>Story Finder</div>", unsafe_allow_html=True)
    st.markdown("<div class='description'>Upload an image to find related stories from classic English literature.</div>", unsafe_allow_html=True)

    # File uploader section
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        image_path = "uploaded_image.jpg"
        with open(image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.image(image_path, caption="Uploaded Image", use_column_width=True)

        api_key = "10791cfe15ba477521ea25bbdc736eae4dc294c99b445272426ada30f065e1af"  # Replace with your actual SerpAPI key

        st.write("**Searching for related stories based on characters detected in the image...**")
        results = identify_story_from_web(image_path, api_key)

        if results:
            st.markdown("<div class='subheader'>Stories Found:</div>", unsafe_allow_html=True)
            for result in results:
                with st.container():
                    st.markdown(f"<div class='story-card'>", unsafe_allow_html=True)
                    st.markdown(f"<div class='story-title'>{result['title']}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div class='story-author'>Author: {result['author']}</div>", unsafe_allow_html=True)
                    st.markdown(f"<a href='{result['source']}' class='story-link'>Read more...</a>", unsafe_allow_html=True)
                    st.markdown(f"</div>", unsafe_allow_html=True)
        else:
            st.write("**No related stories found.**")

if __name__ == "__main__":
    main()
