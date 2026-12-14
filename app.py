from pathlib import Path
import string

import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered",
)


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --lime: #B7F000;
        --lime-dark: #8DBB00;
        --black: #101010;
        --white: #FFFFFF;
    }

    .stApp {
        background: #F5F5F2;
        color: #101010;
    }

    .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3,
    [data-testid="stSubheader"],
    [data-testid="stSubheader"] p,
    [data-testid="stMarkdown"] h1,
    [data-testid="stMarkdown"] h2,
    [data-testid="stMarkdown"] h3 {
        color: #101010 !important;
        opacity: 1 !important;
        font-weight: 800 !important;
    }

    .hero {
        background: linear-gradient(120deg, #101010 0%, #252525 72%, #344500 100%);
        padding: 2.1rem;
        border: 1px solid #B7F000;
        border-radius: 20px;
        margin-bottom: 1.6rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.14);
    }

    .hero h1 {
        color: #B7F000 !important;
        font-size: 2.25rem;
        font-weight: 850;
        margin: 0 0 0.55rem 0;
    }

    .hero p {
        color: #FFFFFF !important;
        font-size: 1rem;
        margin: 0;
    }

    [data-testid="stTextArea"] label,
    [data-testid="stTextArea"] label p,
    [data-testid="stTextArea"] label span {
        color: #101010 !important;
        -webkit-text-fill-color: #101010 !important;
        font-weight: 800 !important;
        font-size: 1.05rem !important;
        opacity: 1 !important;
    }

    [data-testid="stTextArea"] textarea {
        background: #FFFFFF !important;
        color: #101010 !important;
        -webkit-text-fill-color: #101010 !important;
        caret-color: #8DBB00 !important;
        border: 2px solid #222222 !important;
        border-radius: 13px !important;
        font-size: 1rem !important;
        opacity: 1 !important;
        box-shadow: 0 3px 0 rgba(183, 240, 0, 0.18);
    }

    [data-testid="stTextArea"] textarea::placeholder {
        color: #555555 !important;
        -webkit-text-fill-color: #555555 !important;
        opacity: 1 !important;
    }

    div.stButton > button {
        min-height: 2.85rem;
        border-radius: 10px;
        font-weight: 700;
        border: 1.5px solid #101010;
        background: #101010;
        color: #FFFFFF;
        transition: all 0.15s ease-in-out;
    }

    div.stButton > button:hover {
        border-color: #8DBB00;
        background: #252525;
        color: #B7F000;
    }

    div.stButton > button[kind="primary"] {
        background: #B7F000 !important;
        border: 2px solid #101010 !important;
        color: #101010 !important;
        font-weight: 850 !important;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #A5D900 !important;
        border-color: #101010 !important;
        color: #101010 !important;
    }

    .result {
        padding: 1.2rem 1.3rem;
        border-radius: 14px;
        margin-top: 1rem;
        border: 2px solid transparent;
    }

    .spam-result {
        background: #1B1B1B;
        border-color: #B7F000;
        color: #FFFFFF;
    }

    .ham-result {
        background: #F0FFD0;
        border-color: #8DBB00;
        color: #172000;
    }

    .result-heading {
        font-size: 1.3rem;
        font-weight: 850;
        margin-bottom: 0.35rem;
    }

    .result-text {
        font-size: 0.95rem;
        margin: 0;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    [data-testid="stExpander"] {
        border: 1px solid #333333;
        border-radius: 10px;
    }

    hr {
        border-color: #777777 !important;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Paths and model loading
# The saved artifact must be the complete fitted Pipeline
# saved from the notebook as spam_svc_pipeline.joblib.
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "spam_svc_pipeline.joblib",
    BASE_DIR / "models" / "spam_svc_pipeline.joblib",
]


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


model_path = next(
    (path for path in MODEL_CANDIDATES if path.is_file()),
    None,
)

model = None
model_load_error = None

if model_path is not None:
    try:
        model = load_model(str(model_path))
    except Exception as exc:
        model_load_error = f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------
# NLTK setup
# ------------------------------------------------------------
@st.cache_resource
def load_nltk_tools():
    required_resources = [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]

    for package_name, resource_path in required_resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            downloaded = nltk.download(package_name, quiet=True)
            if not downloaded:
                raise RuntimeError(
                    f"Could not download NLTK resource: {package_name}"
                )

    english_stopwords = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    return english_stopwords, stemmer


english_stopwords = None
stemmer = None
nlp_load_error = None

try:
    english_stopwords, stemmer = load_nltk_tools()
except Exception as exc:
    nlp_load_error = f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------
# Text preprocessing
# This follows notebook cell 37:
# lowercase -> word_tokenize -> isalnum filter ->
# stopword/punctuation removal -> Porter stemming.
# ------------------------------------------------------------
def transform_text(text: str, stop_words: set, porter_stemmer) -> str:
    text = text.lower()
    tokens = nltk.word_tokenize(text)

    filtered_tokens = []
    for token in tokens:
        if token.isalnum():
            if (
                token not in stop_words
                and token not in string.punctuation
            ):
                filtered_tokens.append(token)

    stemmed_tokens = [
        porter_stemmer.stem(token)
        for token in filtered_tokens
    ]

    return " ".join(stemmed_tokens)


# ------------------------------------------------------------
# Session-state callbacks
# These callbacks run before Streamlit creates/redraws
# the keyed text-area widget, avoiding widget state errors.
# ------------------------------------------------------------
if "sms_message" not in st.session_state:
    st.session_state["sms_message"] = ""

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

if "prediction_error" not in st.session_state:
    st.session_state["prediction_error"] = None


def use_spam_example():
    st.session_state["sms_message"] = (
        "Congratulations! You have won a free prize. "
        "Call now to claim your cash reward."
    )
    st.session_state["prediction_result"] = None
    st.session_state["prediction_error"] = None


def use_ham_example():
    st.session_state["sms_message"] = (
        "Hey, are we still meeting for lunch tomorrow?"
    )
    st.session_state["prediction_result"] = None
    st.session_state["prediction_error"] = None


def clear_message():
    st.session_state["sms_message"] = ""
    st.session_state["prediction_result"] = None
    st.session_state["prediction_error"] = None


def message_changed():
    st.session_state["prediction_result"] = None
    st.session_state["prediction_error"] = None


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🛡️ SMS Spam Detector</h1>
        <p>
            Enter a text message below to check whether it is
            spam or a legitimate message.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Setup feedback
# ------------------------------------------------------------
if model_path is None:
    st.error(
        "Model file not found. Place spam_svc_pipeline.joblib "
        "in the same folder as app.py."
    )

if model_load_error:
    st.error("The model file could not be loaded.")
    with st.expander("Model loading details"):
        st.code(model_load_error)

if nlp_load_error:
    st.error("NLTK resources could not be loaded.")
    with st.expander("NLTK setup details"):
        st.code(nlp_load_error)


# ------------------------------------------------------------
# Message input and example buttons
# ------------------------------------------------------------
st.subheader("Enter your SMS message")

button_col1, button_col2, button_col3 = st.columns([1, 1, 0.65])

with button_col1:
    st.button(
        "Try spam example",
        use_container_width=True,
        on_click=use_spam_example,
    )

with button_col2:
    st.button(
        "Try normal message",
        use_container_width=True,
        on_click=use_ham_example,
    )

with button_col3:
    st.button(
        "Clear",
        use_container_width=True,
        on_click=clear_message,
    )

message = st.text_area(
    "SMS message",
    key="sms_message",
    height=180,
    placeholder="Type or paste your SMS message here...",
    label_visibility="visible",
    on_change=message_changed,
    help="Enter the complete SMS message you want to classify.",
)

can_predict = (
    model is not None
    and english_stopwords is not None
    and stemmer is not None
)

analyze_clicked = st.button(
    "🔍  Analyze message",
    type="primary",
    use_container_width=True,
    disabled=not can_predict,
)


# ------------------------------------------------------------
# Prediction
# IMPORTANT:
# SVC in the notebook is created with probability=False.
# Therefore, use predict() only. Do NOT call predict_proba()
# or display a probability/confidence percentage.
#
# The notebook's best_model is a Pipeline containing:
# TF-IDF(max_features=3000, ngram_range=(1, 2),
#        min_df=2, sublinear_tf=True) + SVC.
# Pass the notebook-preprocessed text to that Pipeline.
# The Pipeline performs TF-IDF internally.
# ------------------------------------------------------------
if analyze_clicked:
    if not message.strip():
        st.warning("Please enter a message before analyzing it.")
    else:
        try:
            processed_message = transform_text(
                message,
                english_stopwords,
                stemmer,
            )

            if not processed_message.strip():
                st.warning(
                    "No usable words remained after preprocessing. "
                    "Please enter a message containing more words."
                )
            else:
                # Do not call predict_proba() for this SVC model.
                predicted_label = model.predict([processed_message])[0]

                # Notebook label encoding: 0 = Ham, 1 = Spam.
                if predicted_label not in (0, 1):
                    raise ValueError(
                        f"Unexpected prediction label: {predicted_label}. "
                        "Expected 0 for Ham or 1 for Spam."
                    )

                st.session_state["prediction_result"] = int(predicted_label)
                st.session_state["prediction_error"] = None

        except Exception as exc:
            st.session_state["prediction_result"] = None
            st.session_state["prediction_error"] = (
                f"{type(exc).__name__}: {exc}"
            )


# ------------------------------------------------------------
# Display prediction or useful error details
# ------------------------------------------------------------
if st.session_state["prediction_error"]:
    st.error("Prediction failed. See the technical details below.")
    with st.expander("Prediction error details", expanded=True):
        st.code(st.session_state["prediction_error"])

prediction = st.session_state["prediction_result"]

if prediction == 1:
    st.markdown(
        """
        <div class="result spam-result">
            <div class="result-heading">🚨 Spam Detected</div>
            <p class="result-text">
                The model classified this message as spam.
                Be careful with suspicious links, prize claims,
                and requests for money or personal information.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif prediction == 0:
    st.markdown(
        """
        <div class="result ham-result">
            <div class="result-heading">✅ Likely a Legitimate Message (Ham)</div>
            <p class="result-text">
                The model classified this message as ham.
                Still be cautious with unexpected links or requests.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.markdown("---")
st.caption(
    "Built with Python, NLTK, Scikit-learn and Streamlit. "
    "Automated predictions may be incorrect."
)
