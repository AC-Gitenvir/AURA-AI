# Aura AI - Final B.Tech Project Version
# Features: Thread-Safe Live Emotion Analysis, Stateful AI Chat (Memory), STUN Server Stabilization
# Fix: Corrected Gemini Chat logic and resolved Streamlit deprecation warnings for image rendering.

import streamlit as st
import cv2
from fer import FER
import google.generativeai as genai
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode, RTCConfiguration
import numpy as np
import time
import base64
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Aura AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- ASSET PATHS ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(SCRIPT_DIR, "static")
SPLASH_IMAGE_FILENAME = "splash_background.png"
DASHBOARD_IMAGE_FILENAME = "dashboard_background.png"
SIDEBAR_ICON_FILENAME = "sidebar_icon.png"

# --- HELPER: IMAGE ENCODING ---
def get_base64_image(file_path):
    if os.path.exists(file_path):
        try:
            with open(file_path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        except: return None
    return None

# --- CUSTOM CSS STYLING ---
def apply_custom_styles():
    splash_bg = get_base64_image(os.path.join(STATIC_DIR, SPLASH_IMAGE_FILENAME))
    dash_bg = get_base64_image(os.path.join(STATIC_DIR, DASHBOARD_IMAGE_FILENAME))
    
    splash_css = f'background-image: url("data:image/png;base64,{splash_bg}");' if splash_bg else "background-color: #0e1117;"
    dash_css = f"""
        [data-testid="stAppViewContainer"] {{
            background-image: url("data:image/png;base64,{dash_bg}");
            background-size: cover;
        }}
    """ if dash_bg else ""

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    body {{ font-family: 'Inter', sans-serif; }}

    /* Splash Screen overlay */
    .splash-container {{ 
        display: flex; justify-content: center; align-items: center; 
        height: 100vh; width: 100vw; position: fixed; top: 0; left: 0; z-index: 9999;
        {splash_css} background-size: cover;
    }}
    .splash-title {{ 
        font-size: 5rem; font-weight: 800; color: #fff; 
        text-shadow: 0 0 10px #22d3ee, 0 0 20px #22d3ee, 0 0 40px #22d3ee, 0 0 80px #22d3ee;
        animation: pulse 2s infinite; 
    }}
    @keyframes pulse {{ 0% {{ opacity: 0.7; }} 50% {{ opacity: 1; }} 100% {{ opacity: 0.7; }} }}

    /* UI Tweaks */
    .stApp > header, footer {{ visibility: hidden; }}
    {dash_css}
    [data-testid="stAppViewContainer"] > .main::before {{
        content: ""; position: absolute; top: 0; left: 0; right: 0; bottom: 0;
        background-color: rgba(14, 17, 23, 0.85); z-index: -1;
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"] > div:first-child {{ background-color: #08052e; }}
    [data-testid="stSidebar"] .stButton > button {{
        background-color: #111827; color: #e2e8f0; border: 1px solid #4a5568;
        border-radius: 8px; transition: 0.3s; width: 100%;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{
        border-color: #22d3ee; box-shadow: 0 0 15px rgba(34, 211, 238, 0.4);
    }}

    /* Component Cards */
    .card {{
        background-color: rgba(23, 37, 72, 0.85); border: 1px solid #374151;
        padding: 25px; border-radius: 15px; text-align: center; margin-bottom: 20px;
    }}
    .emotion-badge {{ font-size: 1.4rem; font-weight: 700; color: #22d3ee; padding: 10px; border-radius: 10px; background: rgba(34, 211, 238, 0.1); margin-top: 15px; }}
    </style>
    """, unsafe_allow_html=True)

# --- AI CONFIGURATION ---
@st.cache_resource
def load_fer_model():
    # Use fast engine for smooth live video
    return FER(mtcnn=False)

def get_gemini_model():
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
        genai.configure(api_key=api_key)
        system_instr = (
            "You are Aura AI, a compassionate and supportive companion. "
            "Your goal is to provide warm, empathetic, and concise responses (1-2 sentences). "
            "Never repeat yourself and always adapt to the user's specific context."
        )
        return genai.GenerativeModel(model_name='gemini-1.5-flash', system_instruction=system_instr)
    except:
        return None

# --- WEBRTC RTC CONFIGURATION ---
RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# --- SESSION STATE ---
if "active_view" not in st.session_state: st.session_state.active_view = "home"
if "splash_done" not in st.session_state: st.session_state.splash_done = False
if "messages" not in st.session_state: st.session_state.messages = []
if "emotion_buffer" not in st.session_state: st.session_state.emotion_buffer = []
if "has_proactive_triggered" not in st.session_state: st.session_state.has_proactive_triggered = False

# --- VIDEO TRANSFORMER CLASS ---
class EmotionTransformer(VideoTransformerBase):
    def __init__(self):
        self.detector = load_fer_model()
        self.latest_emotion = "Neutral"

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        results = self.detector.detect_emotions(img)
        
        if results:
            data = results[0]
            emotions = data["emotions"]
            dominant = max(emotions, key=emotions.get)
            self.latest_emotion = dominant
            
            # Draw UI
            (x, y, w, h) = data["box"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(img, dominant.capitalize(), (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            
        return img

# --- COMPONENT: CHATBOT RESPONSE (WITH MEMORY) ---
def get_aura_ai_message(prompt, trigger_type="user"):
    model = get_gemini_model()
    if not model: return "AI System is initializing. Please check .streamlit/secrets.toml"
    
    gemini_history = []
    for msg in st.session_state.messages:
        role = "user" if msg["role"] == "user" else "model"
        gemini_history.append({"role": role, "parts": [msg["content"]]})
    
    try:
        chat_session = model.start_chat(history=gemini_history)
        
        if trigger_type == "proactive":
            final_prompt = f"I noticed you look {prompt}. Please start a gentle conversation with me."
        else:
            final_prompt = prompt
            
        response = chat_session.send_message(final_prompt)
        return response.text
    except Exception:
        try:
            response = model.generate_content(prompt)
            return response.text
        except:
            return "I'm right here with you. Please tell me more about how you're feeling."

# --- PAGE RENDERING ---

def render_home():
    st.markdown(f"""
        <div style="text-align: center; margin-top: 12vh;">
            <h1 style="font-size: 4.5rem; color: #22d3ee; margin-bottom: 0;">Aura AI</h1>
            <p style="font-size: 1.3rem; color: #9ca3af; margin-top: 0;">Live Emotional Analysis & Intelligent Companionship</p>
            <div style="width: 120px; height: 2px; background: #374151; margin: 30px auto;"></div>
            <p style="font-size: 1.7rem; font-weight: 600; color: #fff;">Project by AYUSH CHOUDHARY</p>
        </div>
    """, unsafe_allow_html=True)

def render_analysis():
    st.markdown('<div class="card"><h2>Live Sentiment Analysis</h2>', unsafe_allow_html=True)
    
    webrtc_ctx = webrtc_streamer(
        key="aura-video-stream-v4",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        video_transformer_factory=EmotionTransformer,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    
    current_emo = "Neutral"
    if webrtc_ctx.video_transformer:
        current_emo = webrtc_ctx.video_transformer.latest_emotion
        st.session_state.emotion_buffer.append(current_emo)
        if len(st.session_state.emotion_buffer) > 30:
            st.session_state.emotion_buffer.pop(0)

    st.markdown(f'<div class="emotion-badge">Dominant Emotion: {current_emo.capitalize()}</div></div>', unsafe_allow_html=True)

    # --- PROACTIVE LOGIC ---
    hist = st.session_state.emotion_buffer
    triggers = ["sad", "angry", "fear", "disgust", "surprise"]
    
    if len(hist) >= 25 and not st.session_state.has_proactive_triggered:
        most_common = max(set(hist), key=hist.count)
        if most_common in triggers and hist.count(most_common) > 18:
            msg = get_aura_ai_message(most_common, trigger_type="proactive")
            st.session_state.messages.append({"role": "assistant", "content": msg})
            st.session_state.has_proactive_triggered = True
            st.session_state.active_view = "chat"
            st.rerun()

def render_chat():
    st.markdown('<div class="card" style="margin-bottom:10px;"><h2>Aura AI Companion</h2></div>', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="✨" if msg["role"]=="assistant" else "👤"):
            st.write(msg["content"])
            
    if prompt := st.chat_input("Tell Aura AI how you are feeling..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"): 
            st.write(prompt)
            
        with st.spinner("Aura is thinking..."):
            response = get_aura_ai_message(prompt)
            st.session_state.messages.append({"role": "assistant", "content": response})
            with st.chat_message("assistant", avatar="✨"): 
                st.write(response)
        st.rerun()

def render_about():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<h2>About Aura AI</h2>', unsafe_allow_html=True)
    st.markdown("""
    **Aura AI** is a state-of-the-art interactive application designed to bridge the gap between human emotion and artificial intelligence. 
    It serves as a comprehensive B.Tech project demonstrating real-world AI implementation.

    ### Core Modules
    1. **Live Emotion Analysis:** Captures live video and classifies expressions in real-time using high-speed facial landmark detection.
    2. **Proactive AI Companion:** Integrated chatbot powered by Gemini 1.5 Flash that initiates support if it detects distress.

    ### Technical Architecture
    - **Frontend:** Streamlit with Custom CSS injection.
    - **Stream Engine:** streamlit-webrtc with Google STUN protocol.
    - **Vision Brain:** FER (Face Emotion Recognition).
    - **Language Brain:** Google Generative AI (Gemini API).

    *Created by AYUSH CHOUDHARY*
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# --- MAIN APP FLOW ---
if not st.session_state.splash_done:
    apply_custom_styles()
    st.markdown('<div class="splash-container"><h1 class="splash-title">Aura AI</h1></div>', unsafe_allow_html=True)
    time.sleep(4) 
    st.session_state.splash_done = True
    st.rerun()
else:
    apply_custom_styles()
    with st.sidebar:
        st.markdown('<h1 style="color:#22d3ee; font-size: 2.2rem; margin-bottom: 0;">Aura AI</h1>', unsafe_allow_html=True)
        st.write("---")
        if st.button("🏠 Home Dashboard", use_container_width=True):
            st.session_state.active_view = "home"
            st.rerun()
        if st.button("🙂 Live Analysis", use_container_width=True):
            st.session_state.active_view = "analysis"
            st.rerun()
        if st.button("💬 AI Companion", use_container_width=True):
            st.session_state.active_view = "chat"
            st.rerun()
        if st.button("ℹ️ About Aura AI", use_container_width=True):
            st.session_state.active_view = "about"
            st.rerun()
        st.write("---")
        icon_path = os.path.join(STATIC_DIR, SIDEBAR_ICON_FILENAME)
        if os.path.exists(icon_path):
            # FIXED: Utilized use_container_width instead of the deprecated use_column_width
            st.image(icon_path, use_container_width=True)

    if st.session_state.active_view == "analysis":
        render_analysis()
    elif st.session_state.active_view == "chat":
        render_chat()
    elif st.session_state.active_view == "about":
        render_about()
    else:
        render_home()