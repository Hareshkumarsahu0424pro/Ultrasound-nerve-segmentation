import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
st.set_page_config(
    page_title="🧠 U-NET SEGMENTATION",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS styling
st.markdown("""
    <style>
        /* Background and text */
        .stApp {
            background-color: #F0F4F8;
            color: #333333;
            font-family: 'Segoe UI', sans-serif;
        }
        /* Header styling */
        h1 {
            text-align: center;
            color: #2E8B57;
            font-weight: 800;
            letter-spacing: 1px;
        }
        h3 {
            color: #4B0082;
            font-weight: 700;
        }
        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #E8F5E9;
        }
        /* Buttons */
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            border-radius: 10px;
            height: 3em;
            width: 100%;
            font-size: 1em;
        }
        .stButton>button:hover {
            background-color: #388E3C;
            color: #ffffff;
        }
        /* Columns spacing */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        /* Image captions */
        .caption {
            text-align: center;
            font-weight: bold;
            color: #2F4F4F;
        }
    </style>
""", unsafe_allow_html=True)
def load_unet_model():
    model=load_model("unet_segmentation_model.h5",compile=False)
    return model
model=load_unet_model()
img_size=128
def preprocess_image(image):
    img=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2GRAY)
    img=cv2.resize(img,(img_size,img_size))
    img=img.astype(np.float32)/255.0
    img=np.expand_dims(img,axis=(0,-1))
    return img
def predict_mask(image):
    pred=model.predict(image)[0]
    mask=(pred>0.5).astype(np.uint8).squeeze()
    return mask
def overlay_mask(original,mask):
    original_resized=cv2.resize(original,(img_size,img_size))
    if len(original_resized.shape)==2:
        original_resized=cv2.cvtColor(original_resized,cv2.COLOR_GRAY2BGR)
    mask_color=np.zeros_like(original_resized)
    mask_color[:,:,1]=mask*255
    overlay=cv2.addWeighted(original_resized,0.7,mask_color,0.3,0)
    return overlay

st.set_page_config(page_title="U-NET DEPLOYMENT",layout="wide")
st.markdown("<h1 style='text-align:center;color:#4CAF50;'>U-NET SEGMENTATION DEPLOYMNET</h1>",unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>UPLOAD IMAGE TO GET THE PREDICTION.</P>",unsafe_allow_html=True)
st.sidebar.header("UPLOAD SECTION")

uploaded_file=st.file_uploader("UPLOAD AN IMAGE",type=["png","jpeg","jpg","tif"])
if uploaded_file is not None:
    st.sidebar.success("IMAGE UPLOADED SUCCESFULLY")
    st.image(uploaded_file,caption="UPLOADED IMAGE",use_column_width=True)
    image=Image.open(uploaded_file).convert("RGB")
    image_np=np.array(image)

    preprocessed=preprocess_image(image)
    pred_mask=predict_mask(preprocessed)

    overlay=overlay_mask(image_np,pred_mask)

    st.markdown("prediction result")
    col1,col2,col3=st.columns(3)
    with col1:
        st.image(image_np,caption="original",use_container_width=True,channels="RGB")
    with col2:
        st.image(pred_mask*255,caption="predicted mask",use_container_width=True,channels="GRAY")
    with col3:
        st.image(overlay,caption="overlay",use_container_width=True,channels="RGB")
else:
    st.info("please upload an image from the slidebar")
