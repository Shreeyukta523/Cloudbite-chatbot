import streamlit as st
import json
import pickle
import torch
import streamlit.components.v1 as components
from chatbot import ChatbotModel, predict_class, get_response, train_model

# Enable/disable TTS
TTS_ENABLED = True

def speak_js(text):
    escaped_text = text.replace('"', '\\"')
    components.html(f"""
        <script>
        var msg = new SpeechSynthesisUtterance("{escaped_text}");
        window.speechSynthesis.speak(msg);
        </script>
    """, height=0)

# Page config
st.set_page_config(page_title="CloudBite Chatbot", page_icon="🍔", layout="centered")

# Inject CSS for UI colors
st.markdown("""
    <style>
        body {
            background-color: #fffaf0; /* Vanilla Cream */
        }
        .title {
            color: #b7794e;  /* Warm caramel */
            font-weight: bold;
            text-align: center;
        }
        .chat-message.user {
            background-color: #fef3e2;  /* Light apricot */
            color: #3e2f1c;
            padding: 10px;
            border-radius: 10px;
            margin-bottom: 5px;
        }
        .chat-message.assistant {
            background-color: #f6f1eb;  /* Light almond */
            color: #3f2e20;
            padding: 10px;
            border-radius: 10px;
            margin-bottom: 5px;
        }
        .stButton>button {
            background-color: #dec393; /* Light biscuit brown */
            color: black;
            font-weight: bold;
            border-radius: 10px;
        }
        .stTextInput>div>input {
            background-color: #fdf6ec; /* Soft melon tint */
            color: #3e2f1c;
        }
    </style>
""", unsafe_allow_html=True)


# Session state initialization
if 'trained' not in st.session_state:
    st.session_state.trained = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'greeted' not in st.session_state:
    st.session_state.greeted = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'chat_started' not in st.session_state:
    st.session_state.chat_started = False

# ---------------- TRAINING SECTION ----------------
st.markdown('<h1 class="title">🍔 CloudBite Chatbot</h1>', unsafe_allow_html=True)
st.markdown("Train your restaurant chatbot assistant.")

with st.form("train_form"):
    name = st.text_input("👤 Enter Your Name")
    epochs = st.slider("🔁 Number of Training Epochs", min_value=100, max_value=50000, value=1000, step=100)
    submitted = st.form_submit_button("🧠 Train Chatbot")

if submitted:
    with st.spinner("🔧 Training chatbot, please wait..."):
        st.session_state.username = name
        st.session_state.greeted = False
        st.session_state.chat_history = []
        progress_bar = st.progress(0)
        train_model(epochs, progress_bar)
    st.success(f"✅ Training complete, {name}!")
    st.session_state.trained = True

# ---------------- "Chat with Bot" Button ----------------
if st.session_state.trained and not st.session_state.chat_started:
    st.markdown("---")
    if st.button("💬 Chat with Bot"):
        st.session_state.chat_started = True

# ---------------- CHAT INTERFACE ----------------
if st.session_state.trained and st.session_state.chat_started:
    st.markdown("## 💬 Chat Interface")

    # Load resources
    with open('intents.json', encoding='utf-8') as f:
        intents = json.load(f)
    words = pickle.load(open('words.pkl', 'rb'))
    classes = pickle.load(open('classes.pkl', 'rb'))
    model = ChatbotModel(len(words), 512, len(classes))
    model.load_state_dict(torch.load("best_chatbot.pth"))
    model.eval()

    # Initial greeting
    if not st.session_state.greeted:
        greeting = f"Hello, {st.session_state.username}! I'm your CloudBite assistant. Here for your service 🍽️"
        st.session_state.chat_history.append(("assistant", greeting))
        if TTS_ENABLED:
            speak_js(greeting)
        st.session_state.greeted = True

    # Show chat history
    for role, message in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(f'<div class="chat-message {role}">{message}</div>', unsafe_allow_html=True)

    # Chat input
    user_input = st.chat_input("Type your message here...")

    if user_input:
        st.session_state.chat_history.append(("user", user_input))
        intent_tag = predict_class(user_input, model, words, classes)
        response = get_response(intent_tag, intents)
        st.session_state.chat_history.append(("assistant", response))

        with st.chat_message("user"):
            st.markdown(f'<div class="chat-message user">{user_input}</div>', unsafe_allow_html=True)
        with st.chat_message("assistant"):
            st.markdown(f'<div class="chat-message assistant">{response}</div>', unsafe_allow_html=True)

        if TTS_ENABLED:
            speak_js(response)
