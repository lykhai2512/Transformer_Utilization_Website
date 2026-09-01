"""
Streamlit App for ViHSD Inference
Simple web interface for hate speech detection with PhoBERT

Run: streamlit run app_streamlit.py
"""

import streamlit as st
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path.cwd() / 'src'))

from models.PhoBERT import PhoBERTClassifier
from models.tokenizer import load_tokenizer
from preprocess.preprocess import preprocess_text, load_teencode_dictionary


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ViHSD Classifier",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLES
# ============================================================

st.markdown("""
    <style>
        .main {
            padding: 2rem;
        }
        .stTextArea textarea {
            font-size: 16px;
            line-height: 1.5;
        }
        .result-box {
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 5px solid;
        }
        .clean {
            background-color: #d4edda;
            border-left-color: #28a745;
            color: #155724;
        }
        .offensive {
            background-color: #fff3cd;
            border-left-color: #ffc107;
            color: #856404;
        }
        .hate {
            background-color: #f8d7da;
            border-left-color: #dc3545;
            color: #721c24;
        }
        .confidence-bar {
            margin-top: 0.5rem;
        }
    </style>
""", unsafe_allow_html=True)


# ============================================================
# CACHE & LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    """Load model from checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = PhoBERTClassifier(
        model_name="vinai/phobert-base",
        num_labels=3,
        dropout=0.1,
    )
    
    # Load checkpoint
    checkpoint_path = Path("weight/best.pth")
    
    if not checkpoint_path.exists():
        st.error(f"❌ Model not found: {checkpoint_path}")
        st.stop()
    
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, device


@st.cache_resource
def load_model_assets():
    """Load tokenizer and preprocessing resources."""
    tokenizer = load_tokenizer("vinai/phobert-base")
    teencode_dict = load_teencode_dictionary("data/teencode.json")
    return tokenizer, teencode_dict


# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def predict(text: str, model, tokenizer, device):
    """
    Predict label for input text.
    
    Returns:
        label_id, label_name, confidence
    """
    
    # Preprocess
    teencode_dict = load_model_assets()[1]
    preprocessed = preprocess_text(text, teencode_dict)
    
    # Tokenize
    encoded = tokenizer(
        preprocessed,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    
    # Move to device
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    
    # Forward pass
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    
    # Get prediction
    probabilities = torch.softmax(logits, dim=-1)
    label_id = torch.argmax(logits, dim=-1).item()
    confidence = probabilities[0, label_id].item()
    
    return label_id, probabilities[0].cpu().numpy()


# ============================================================
# MAIN APP
# ============================================================

def main():
    # Header
    st.title("🎯 ViHSD Classifier")
    st.markdown("**Vietnamese Hate Speech Detection using PhoBERT**")
    
    st.divider()
    
    # Load model
    with st.spinner("⏳ Loading model..."):
        model, device = load_model()
        tokenizer, teencode_dict = load_model_assets()
    
    st.success("✅ Model loaded successfully!")
    
    st.divider()
    
    # Sidebar - Info & Settings
    with st.sidebar:
        st.header("📋 About")
        st.markdown("""
        This is a hate speech detection model for Vietnamese text.
        
        **Classes:**
        - 🟢 **CLEAN**: Non-offensive content
        - 🟡 **OFFENSIVE**: Offensive language
        - 🔴 **HATE**: Hate speech
        
        **Model:** PhoBERT-base  
        **Dataset:** ViHSD
        """)
        
        st.divider()
        
        st.header("⚙️ Settings")
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum confidence to show prediction",
        )
        
        show_preprocessing = st.checkbox(
            "Show Preprocessing",
            value=False,
            help="Display preprocessed text",
        )
        
        show_probabilities = st.checkbox(
            "Show Probabilities",
            value=True,
            help="Display confidence for all classes",
        )
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Input Text")
        user_input = st.text_area(
            "Enter Vietnamese text to classify:",
            value="",
            height=150,
            placeholder="Nhập text tiếng Việt ở đây...",
            label_visibility="collapsed",
        )
    
    with col2:
        st.header("🎯 Examples")
        
        examples = [
            ("Em được làm fan cứng luôn rồi ❤️", "CLEAN"),
            ("Đậu văn cường giờ giống thằng sida hơn", "OFFENSIVE"),
            ("Lũ côn đồ vô nhân tính", "HATE"),
        ]
        
        for example_text, example_label in examples:
            if st.button(f"📌 {example_label}", key=example_text[:20]):
                st.session_state.user_input = example_text
    
    st.divider()
    
    # Prediction button
    if st.button("🚀 Classify", use_container_width=True, type="primary"):
        
        if not user_input.strip():
            st.warning("⚠️ Please enter some text!")
        
        else:
            
            # Predict
            with st.spinner("🔍 Analyzing..."):
                label_id, probabilities = predict(
                    user_input,
                    model,
                    tokenizer,
                    device,
                )
            
            # Label names
            label_names = {
                0: "CLEAN",
                1: "OFFENSIVE",
                2: "HATE",
            }
            
            label_name = label_names[label_id]
            confidence = probabilities[label_id]
            
            # Show preprocessing if enabled
            if show_preprocessing:
                with st.expander("👀 Preprocessing Details"):
                    preprocessed = preprocess_text(user_input, teencode_dict)
                    
                    st.markdown("**Original:**")
                    st.text(user_input)
                    
                    st.markdown("**Preprocessed:**")
                    st.text(preprocessed)
            
            # Show result
            st.divider()
            st.header("📊 Result")
            
            # Color coding
            color_map = {
                "CLEAN": "clean",
                "OFFENSIVE": "offensive",
                "HATE": "hate",
            }
            
            color_class = color_map[label_name]
            
            # Result box
            result_html = f"""
            <div class="result-box {color_class}">
                <h2>🏷️ Classification: <strong>{label_name}</strong></h2>
                <div class="confidence-bar">
                    <div style="font-size: 18px; margin-bottom: 0.5rem;">
                        Confidence: <strong>{confidence:.1%}</strong>
                    </div>
                    <div style="background-color: rgba(0,0,0,0.1); height: 20px; border-radius: 10px; overflow: hidden;">
                        <div style="background-color: rgba(0,0,0,0.3); height: 100%; width: {confidence*100}%; border-radius: 10px;"></div>
                    </div>
                </div>
            </div>
            """
            
            st.markdown(result_html, unsafe_allow_html=True)
            
            # Show probabilities if enabled
            if show_probabilities:
                st.divider()
                st.header("📈 Confidence Scores")
                
                prob_data = {
                    label_names[i]: float(probabilities[i])
                    for i in range(3)
                }
                
                # Bar chart
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.bar_chart(prob_data)
                
                with col2:
                    st.markdown("**Details:**")
                    for label, prob in prob_data.items():
                        st.write(f"{label}: **{prob:.1%}**")
    
    st.divider()
    
    # Footer
    st.markdown("""
    ---
    **ViHSD Classifier** | PhoBERT-based Hate Speech Detection  
    Built with Streamlit 🎈
    """)


if __name__ == "__main__":
    main()
