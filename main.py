# main.py
# The core Python script for the Aura AI Streamlit application.
# This single file creates the user interface, handles webcam input,
# performs real-time facial emotion analysis, and integrates the Gemini chatbot.

import streamlit as st
import cv2
from fer import FER
import google.generativeai as genai
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode

# --- Page Configuration ---
# Sets the title, icon, and layout for the Streamlit page.
st.set_page_config(
    page_title="Aura AI - Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- App Title and Description ---
st.title("Aura AI 🔮")
st.markdown("Real-time sentiment analysis and a supportive AI companion, all in one place.")

# --- Gemini API and Chatbot Configuration ---
# Securely load the Gemini API key from Streamlit's secrets management.
# The user needs to create a .streamlit/secrets.toml file with their key.
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    genai.configure(api_key=GEMINI_API_KEY)
except (FileNotFoundError, KeyError):
    st.error("🚨 Gemini API Key not found! Please create a `.streamlit/secrets.toml` file with your API key.")
    st.stop()

# --- Caching and Session State ---
# Use Streamlit's caching to load the emotion detector only once.
@st.cache_resource
def load_emotion_detector():
    """Loads the FER model and returns the detector object."""
    return FER(mtcnn=True)

# Use session state to store the chat history and the last detected emotion.
# This ensures the data persists across app reruns (e.g., when the user interacts).
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'last_emotion' not in st.session_state:
    st.session_state.last_emotion = "N/A"

# --- AI Model Initialization ---
# Load the emotion detector and the Gemini model.
detector = load_emotion_detector()
model = genai.GenerativeModel('gemini-1.5-flash')

# Define the system prompt for the AI companion's personality.
SYSTEM_PROMPT = (
    "You are Aura, a compassionate and supportive AI companion. Your goal is to listen, "
    "understand, and provide gentle, encouraging guidance. You are not a doctor or therapist, "
    "so you must never give medical advice. Instead, focus on empathetic listening and "
    "offering positive, general wellness tips. Keep your responses concise, warm, and supportive, "
    "typically one to three sentences long."
)
# Start the chat session with the model.
chat = model.start_chat(history=[
    {'role': 'user', 'parts': [SYSTEM_PROMPT]},
    {'role': 'model', 'parts': ["Understood. I am Aura. How can I help today?"]}
])


# --- Real-time Video and Emotion Analysis ---
class EmotionTransformer(VideoTransformerBase):
    """
    A class to process video frames, detect faces and emotions,
    and draw the results on the frame.
    """
    def transform(self, frame):
        # Convert the video frame to a NumPy array.
        img = frame.to_ndarray(format="bgr24")
        
        # Detect emotions in the image.
        # The result is a list of dictionaries, one for each detected face.
        result = detector.detect_emotions(img)
        
        # Iterate through each detected face.
        for face in result:
            # Get the bounding box coordinates.
            x, y, w, h = face["box"]
            # Get the dictionary of emotions and their scores.
            emotions = face["emotions"]
            # Find the dominant emotion with the highest score.
            dominant_emotion = max(emotions, key=emotions.get)
            
            # Update the session state with the latest detected emotion.
            st.session_state.last_emotion = f"{dominant_emotion} ({emotions[dominant_emotion]:.2f})"

            # Draw a rectangle around the detected face.
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
            # Put the dominant emotion text above the rectangle.
            cv2.putText(img, dominant_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            
        return img

# --- Main Dashboard Layout ---
# Create a two-column layout for the dashboard.
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Sentiment Analysis Feed")
    # Use streamlit-webrtc to display the webcam feed and process it.
    webrtc_streamer(
        key="emotion_detector",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=EmotionTransformer,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    # Display the last detected emotion below the video feed.
    st.markdown(f"**Last Detected Emotion:** `{st.session_state.last_emotion}`")

with col2:
    st.subheader("AI Companion")
    
    # Display the chat history.
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["text"])

    # Get user input from the chat box.
    if prompt := st.chat_input("How are you feeling?"):
        # Add user message to chat history and display it.
        st.session_state.chat_history.append({"role": "user", "text": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get and display the bot's response.
        with st.chat_message("assistant"):
            with st.spinner("Aura is thinking..."):
                response = chat.send_message(prompt)
                st.markdown(response.text)
        
        # Add bot response to chat history.
        st.session_state.chat_history.append({"role": "assistant", "text": response.text})

