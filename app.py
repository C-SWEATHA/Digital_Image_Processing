

import streamlit as st

import cv2

import numpy as np

import matplotlib.pyplot as plt
 
from modules.enhancement import (

    adjust_brightness_contrast,

    histogram_equalization,

    apply_clahe,

    gaussian_filter,

    median_filter,

    sharpen_image,

    calculate_sharpness

)
 
# ==========================================

# APPLICATION CONFIGURATION

# ==========================================
 
st.set_page_config(

    page_title="Intelligent Image Restoration",

    page_icon="🖼️",

    layout="wide"

)
 
# ==========================================

# SIDEBAR NAVIGATION

# ==========================================
 
st.sidebar.title("Image Restoration")
 
page = st.sidebar.radio(

    "Navigation",

    [

        "Home",

        "Image Enhancement",

        "Frequency Analysis",

        "Image Compression",

        "Segmentation & Morphology",

        "Feature Extraction",

        "AI Blur Classification",

        "Image Restoration",

        "Performance Evaluation"

    ]

)
 
# ==========================================

# COMMON IMAGE UPLOAD

# ==========================================
 
uploaded_file = st.sidebar.file_uploader(

    "Upload an image",

    type=["jpg", "jpeg", "png"]

)
 
image = None
 
if uploaded_file is not None:
 
    file_bytes = np.frombuffer(

        uploaded_file.getvalue(), np.uint8

    )
 
    image = cv2.imdecode(

        file_bytes, cv2.IMREAD_COLOR

    )
 
    if image is not None:

        image = cv2.cvtColor(

            image, cv2.COLOR_BGR2RGB

        )

    else:

        st.error("Unable to read the uploaded image.")
 
# ==========================================

# HOME PAGE

# ==========================================
 
if page == "Home":
 
    st.title("Intelligent Image Restoration System")
 
    st.markdown(

        "AI-Based Blurred Image Restoration and Quality Analysis "

        "Using Digital Image Processing and Machine Learning"

    )
 
    st.divider()
 
    if image is not None:
 
        height, width, channels = image.shape
 
        col1, col2, col3, col4 = st.columns(4)
 
        col1.metric("Width", f"{width} px")

        col2.metric("Height", f"{height} px")

        col3.metric("Channels", channels)
 
        col4.metric(

            "File Size",

            f"{uploaded_file.size / 1024:.2f} KB"

        )
 
        left, right = st.columns(2)
 
        with left:

            st.subheader("Original Image")

            st.image(

                image,

                use_container_width=True

            )
 
        with right:

            st.subheader("Grayscale Image")
 
            gray = cv2.cvtColor(

                image, cv2.COLOR_RGB2GRAY

            )
 
            st.image(

                gray,

                use_container_width=True

            )
 
    else:

        st.info(

            "Upload an image from the sidebar to begin."

        )
 
    st.divider()
 
    st.subheader("Project Features")
 
    col1, col2, col3 = st.columns(3)
 
    with col1:
 
        st.markdown("### Image Enhancement")

        st.write(

            "Brightness, contrast and sharpening."

        )
 
        st.markdown("### Segmentation")

        st.write(

            "Edge detection and morphological operations."

        )
 
    with col2:
 
        st.markdown("### Frequency Analysis")

        st.write(

            "Fourier transform and frequency filtering."

        )
 
        st.markdown("### Feature Extraction")

        st.write(

            "Shape, texture and colour analysis."

        )
 
    with col3:
 
        st.markdown("### AI Classification")

        st.write(

            "Identify different types of image blur."

        )
 
        st.markdown("### Image Restoration")

        st.write(

            "Restore images and evaluate quality."

        )
 
# ==========================================

# IMAGE ENHANCEMENT PAGE

# ==========================================
 
elif page == "Image Enhancement":
 
    st.title("Image Enhancement")
 
    st.write(

        "Improve image quality using spatial filtering, "

        "histogram processing and sharpening techniques."

    )
 
    if image is None:
 
        st.warning(

            "Please upload an image from the sidebar."

        )
 
    else:
 
        # Select enhancement technique

        method = st.selectbox(

            "Select Enhancement Technique",

            [

                "Brightness and Contrast",

                "Histogram Equalization",

                "Adaptive Histogram Equalization (CLAHE)",

                "Gaussian Filter",

                "Median Filter",

                "Image Sharpening"

            ]

        )
 
        # Brightness and contrast

        if method == "Brightness and Contrast":
 
            brightness = st.slider(

                "Brightness",

                -100, 100, 0

            )
 
            contrast = st.slider(

                "Contrast",

                0.5, 3.0, 1.0, 0.1

            )
 
            result = adjust_brightness_contrast(

                image,

                brightness,

                contrast

            )
 
        # Histogram equalization

        elif method == "Histogram Equalization":
 
            result = histogram_equalization(image)
 
        # Adaptive histogram equalization

        elif method == "Adaptive Histogram Equalization (CLAHE)":
 
            result = apply_clahe(image)
 
        # Gaussian filtering

        elif method == "Gaussian Filter":
 
            kernel = st.slider(

                "Kernel Size",

                3, 15, 5,

                step=2

            )
 
            result = gaussian_filter(

                image, kernel

            )
 
        # Median filtering

        elif method == "Median Filter":
 
            kernel = st.slider(

                "Kernel Size",

                3, 15, 5,

                step=2

            )
 
            result = median_filter(

                image, kernel

            )
 
        # Image sharpening

        else:
 
            strength = st.slider(

                "Sharpening Strength",

                0.1, 3.0, 1.0, 0.1

            )
 
            result = sharpen_image(

                image, strength

            )
 
        st.divider()
 
        # ==================================

        # IMAGE COMPARISON

        # ==================================
 
        left, right = st.columns(2)
 
        with left:
 
            st.subheader("Original Image")
 
            st.image(

                image,

                use_container_width=True

            )
 
        with right:
 
            st.subheader("Enhanced Image")
 
            st.image(

                result,

                use_container_width=True

            )
 
        st.divider()
 
        # ==================================

        # QUALITY COMPARISON

        # ==================================
 
        st.subheader("Quality Comparison")
 
        original_sharpness = calculate_sharpness(

            image

        )
 
        processed_sharpness = calculate_sharpness(

            result

        )
 
        col1, col2, col3 = st.columns(3)
 
        col1.metric(

            "Original Sharpness",

            f"{original_sharpness:.2f}"

        )
 
        col2.metric(

            "Processed Sharpness",

            f"{processed_sharpness:.2f}"

        )
 
        if original_sharpness > 0:
 
            change = (

                (processed_sharpness - original_sharpness)

                / original_sharpness

            ) * 100
 
            col3.metric(

                "Sharpness Change",

                f"{change:.2f}%"

            )
 
        else:
 
            col3.metric(

                "Sharpness Change",

                "N/A"

            )
 
        st.caption(

            "Sharpness measures image intensity variations. "

            "A higher score does not always mean better image quality."

        )
 
        st.divider()
 
        # ==================================

        # HISTOGRAM COMPARISON

        # ==================================
 
        st.subheader("Histogram Comparison")
 
        fig, axes = plt.subplots(

            1, 2,

            figsize=(12, 4)

        )
 
        colors = ["red", "green", "blue"]
 
        for index, color in enumerate(colors):
 
            axes[0].hist(

                image[:, :, index].ravel(),

                bins=256,

                range=(0, 256),

                color=color,

                alpha=0.4,

                label=color.upper()

            )
 
            axes[1].hist(

                result[:, :, index].ravel(),

                bins=256,

                range=(0, 256),

                color=color,

                alpha=0.4,

                label=color.upper()

            )
 
        axes[0].set_title("Original Histogram")

        axes[1].set_title("Enhanced Histogram")
 
        for ax in axes:
 
            ax.set_xlabel("Pixel Intensity")

            ax.set_ylabel("Frequency")

            ax.set_xlim(0, 255)

            ax.legend()
 
        fig.tight_layout()
 
        st.pyplot(fig)
 
        plt.close(fig)
 
        st.divider()
 
        # ==================================

        # DOWNLOAD ENHANCED IMAGE

        # ==================================
 
        output = cv2.cvtColor(

            result,

            cv2.COLOR_RGB2BGR

        )
 
        success, buffer = cv2.imencode(

            ".png",

            output

        )
 
        if success:
 
            st.download_button(

                label="Download Enhanced Image",

                data=buffer.tobytes(),

                file_name="enhanced_image.png",

                mime="image/png"

            )
 
# ==========================================

# UPCOMING MODULES

# ==========================================
 
else:
 
    st.title(page)
 
    if image is None:
 
        st.warning(

            "Please upload an image from the sidebar."

        )
 
    else:
 
        st.image(

            image,

            caption="Input Image",

            width=400

        )
 
        st.info(

            "This module will be implemented next."

        )
 
# ==========================================

# SIDEBAR FOOTER

# ==========================================
 
st.sidebar.divider()
 
st.sidebar.caption(

    "DSC4019 - Digital Image Processing"

)
 
st.sidebar.caption(

    "Academic Mini Project"

)

 