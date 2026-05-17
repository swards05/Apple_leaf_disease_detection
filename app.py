# =========================================================
# IMPORT LIBRARIES
# =========================================================

# Streamlit -> Used to build interactive web application UI
import streamlit as st

# PyTorch core library
import torch

# nn -> Used for creating neural network layers
import torch.nn as nn

# Functional utilities like softmax, relu etc.
import torch.nn.functional as F

# NumPy -> Mathematical operations
import numpy as np

# Pandas -> Used for probability table/chart
import pandas as pd

# OpenCV -> Image processing
import cv2

# Matplotlib -> Visualization library
import matplotlib.pyplot as plt

# PIL -> Used to open uploaded images
from PIL import Image

# torchvision transforms -> Image preprocessing
from torchvision import transforms

# torchvision models -> Pretrained models like ViT
from torchvision import models


# =========================================================
# CONFIGURATION
# =========================================================

# Select GPU if available else CPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Disease class labels
class_names = [
    'Alternaria leaf spot',
    'Brown spot',
    'Frogeye leaf spot',
    'Grey spot',
    'Health',
    'Mosaic',
    'Powdery mildew',
    'Rust',
    'Scab'
]


# =========================================================
# IMAGE TRANSFORMATIONS
# =========================================================

transform = transforms.Compose([

    # Resize image to fixed size
    transforms.Resize((224,224)),

    # Convert image to tensor
    transforms.ToTensor(),

    # Normalize image
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# =========================================================
# CHANNEL ATTENTION MODULE
# =========================================================

# Learns WHICH feature channels are important
# Helps model focus on meaningful disease features

class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=8):

        super().__init__()

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Fully connected layers
        self.fc = nn.Sequential(

            nn.Linear(
                channels,
                channels // reduction
            ),

            nn.ReLU(),

            nn.Linear(
                channels // reduction,
                channels
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        # x shape:
        # [batch, channel, height, width]
        b, c, _, _ = x.shape

        # Pool spatial information
        y = self.pool(x).view(b, c)

        # Generate channel attention weights
        y = self.fc(y).view(b, c, 1, 1)

        # Apply attention
        return x * y


# =========================================================
# SPATIAL ATTENTION MODULE
# =========================================================

# Learns WHERE important disease regions exist

class SpatialAttention(nn.Module):

    def __init__(self):

        super().__init__()

        # Convolution for attention map
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=7,
            padding=3
        )

    def forward(self, x):

        # Average pooling across channels
        avg = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        # Max pooling across channels
        mx, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )

        # Concatenate average + max features
        x_cat = torch.cat(
            [avg, mx],
            dim=1
        )

        # Generate spatial attention map
        attn = torch.sigmoid(
            self.conv(x_cat)
        )

        # Apply attention
        return x * attn


# =========================================================
# RFCA BLOCK
# =========================================================

# Residual Feature Channel Attention Block
# Combines:
# 1. CNN feature extraction
# 2. Residual learning
# 3. Channel attention
# 4. Spatial attention

class RFCA_Block(nn.Module):

    def __init__(self, in_ch, out_ch, stride=1):

        super().__init__()

        # First convolution layer
        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            3,
            stride,
            1
        )

        self.bn1 = nn.BatchNorm2d(out_ch)

        # Second convolution layer
        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            3,
            1,
            1
        )

        self.bn2 = nn.BatchNorm2d(out_ch)

        # Channel attention
        self.ca = ChannelAttention(out_ch)

        # Spatial attention
        self.sa = SpatialAttention()

        # Residual shortcut
        self.shortcut = nn.Sequential()

        # Match dimensions if needed
        if stride != 1 or in_ch != out_ch:

            self.shortcut = nn.Sequential(

                nn.Conv2d(
                    in_ch,
                    out_ch,
                    1,
                    stride
                ),

                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):

        # Store identity for residual connection
        identity = self.shortcut(x)

        # First convolution
        out = torch.relu(
            self.bn1(self.conv1(x))
        )

        # Second convolution
        out = self.bn2(
            self.conv2(out)
        )

        # Apply channel attention
        out = self.ca(out)

        # Apply spatial attention
        out = self.sa(out)

        # Residual addition
        out += identity

        # Final activation
        return torch.relu(out)


# =========================================================
# RFCA FEATURE EXTRACTOR
# =========================================================

# Main CNN backbone
# Extracts local disease features:
# - lesions
# - textures
# - spots
# - infected regions

class RFCA_FeatureExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        # Initial convolution layers
        self.stem = nn.Sequential(

            nn.Conv2d(
                3,
                64,
                7,
                2,
                3
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(
                3,
                2,
                1
            )
        )

        # Low-level feature extraction
        self.layer1 = nn.Sequential(
            RFCA_Block(64,64),
            RFCA_Block(64,64)
        )

        # Medium-level feature extraction
        self.layer2 = nn.Sequential(
            RFCA_Block(64,128,2),
            RFCA_Block(128,128)
        )

        # Deep semantic feature extraction
        self.layer3 = nn.Sequential(
            RFCA_Block(128,256,2),
            RFCA_Block(256,256)
        )

        # Complex disease feature extraction
        self.layer4 = nn.Sequential(
            RFCA_Block(256,512,2),
            RFCA_Block(512,512)
        )

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):

        x = self.stem(x)

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)

        # Convert feature map into vector
        x = self.pool(x)

        x = x.flatten(1)

        # Final output:
        # 512-dimensional feature vector
        return x

# =========================================================
# CROSS ATTENTION FUSION
# =========================================================

# Combines CNN features + Vision Transformer features
# CNN -> captures local disease patterns
# ViT -> captures global leaf structure
# Cross Attention learns which transformer features
# are important for CNN features

class CrossAttentionFusion(nn.Module):

    def __init__(self, dim=512):

        super().__init__()

        # Query layer
        # CNN features act as queries
        self.query = nn.Linear(dim, dim)

        # Key layer
        # ViT features act as keys
        self.key = nn.Linear(dim, dim)

        # Value layer
        # ViT features act as values
        self.value = nn.Linear(dim, dim)

        # Softmax converts scores into probabilities
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, cnn_feat, vit_feat):

        # Generate Query from CNN features
        Q = self.query(cnn_feat)

        # Generate Key from ViT features
        K = self.key(vit_feat)

        # Generate Value from ViT features
        V = self.value(vit_feat)

        # Attention score calculation
        attention = self.softmax(
            torch.matmul(Q, K.T)
            / np.sqrt(Q.shape[-1])
        )

        # Generate fused features
        fused = torch.matmul(
            attention,
            V
        )

        return fused


# =========================================================
# FINAL HYBRID FUSION MODEL
# =========================================================

# Main architecture combining:
# 1. RFCA CNN
# 2. Vision Transformer
# 3. Cross Attention Fusion
# 4. Disease Classifier

class FusionModel(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        # =====================================================
        # RFCA CNN BRANCH
        # =====================================================

        # Extracts local disease information
        self.rfca = RFCA_FeatureExtractor()

        # =====================================================
        # VISION TRANSFORMER BRANCH
        # =====================================================

        # Extracts global contextual information
        self.vit = models.vit_b_16(weights=None)

        # Remove original classification head
        self.vit.heads = nn.Identity()

        # Convert ViT features:
        # 768 -> 512 dimensions
        self.vit_projection = nn.Linear(
            768,
            512
        )

        # =====================================================
        # CROSS ATTENTION FUSION
        # =====================================================

        self.cross_attention = (
            CrossAttentionFusion(dim=512)
        )

        # =====================================================
        # FINAL CLASSIFIER
        # =====================================================

        self.classifier = nn.Sequential(

            # Combine CNN + Attention features
            nn.Linear(1024,512),

            nn.ReLU(),

            # Dropout prevents overfitting
            nn.Dropout(0.4),

            # Final disease prediction layer
            nn.Linear(512,num_classes)
        )

    def forward(self, x):

        # =====================================================
        # RFCA FEATURE EXTRACTION
        # =====================================================

        # Local disease features
        cnn_feat = self.rfca(x)

        # =====================================================
        # VISION TRANSFORMER FEATURES
        # =====================================================

        # Global contextual features
        vit_feat = self.vit(x)

        # Dimension reduction
        vit_feat = self.vit_projection(
            vit_feat
        )

        # =====================================================
        # CROSS ATTENTION FUSION
        # =====================================================

        # Fuse local + global features
        attn_feat = self.cross_attention(
            cnn_feat,
            vit_feat
        )

        # =====================================================
        # FEATURE CONCATENATION
        # =====================================================

        combined = torch.cat(
            [cnn_feat, attn_feat],
            dim=1
        )

        # =====================================================
        # DISEASE CLASSIFICATION
        # =====================================================

        logits = self.classifier(combined)

        return logits
    
# =========================================================
# LOAD TRAINED MODEL
# =========================================================

# Cache model
# Prevents reloading every refresh

@st.cache_resource
def load_model():

    # Create model architecture
    model = FusionModel(
        num_classes=len(class_names)
    )

    # Load trained weights
    model.load_state_dict(

        torch.load(
            "models/fusion_model_best.pth",
            map_location=DEVICE
        ),
          strict=False
    )

    # Move model to GPU/CPU
    model.to(DEVICE)

    # Evaluation mode
    model.eval()

    return model


# Load model
model = load_model()


# =========================================================
# GRAD-CAM GLOBAL VARIABLES
# =========================================================

gradients = None
activations = None


# =========================================================
# BACKWARD HOOK
# =========================================================

# Stores gradients during backward pass

def backward_hook(
    module,
    grad_input,
    grad_output
):

    global gradients

    gradients = grad_output[0]


# =========================================================
# FORWARD HOOK
# =========================================================

# Stores activations during forward pass

def forward_hook(
    module,
    input,
    output
):

    global activations

    activations = output


# =========================================================
# REGISTER GRAD-CAM HOOKS
# =========================================================

# Final RFCA convolution layer
target_layer = (
    model.rfca.layer4[-1].conv2
)

# Register forward hook
target_layer.register_forward_hook(
    forward_hook
)

# Register backward hook
target_layer.register_full_backward_hook(
    backward_hook
)


# =========================================================
# GENERATE GRAD-CAM
# =========================================================

# Creates explainability heatmap

def generate_gradcam(image_tensor):

    model.eval()

    # Add batch dimension
    image_tensor = (
        image_tensor.unsqueeze(0)
        .to(DEVICE)
    )

    # Forward pass
    outputs = model(image_tensor)

    # Predicted class
    pred_class = outputs.argmax(dim=1)

    # Zero gradients
    model.zero_grad()

    # Backward pass
    outputs[0, pred_class].backward()

    global gradients
    global activations

    # Average gradients
    pooled_gradients = torch.mean(
        gradients,
        dim=[0,2,3]
    )

    # Activation maps
    activ = activations[0]

    # Weight activations
    for i in range(
        pooled_gradients.shape[0]
    ):

        activ[i,:,:] *= pooled_gradients[i]

    # Generate heatmap
    heatmap = torch.mean(
        activ,
        dim=0
    ).cpu().detach().numpy()

    # ReLU
    heatmap = np.maximum(
        heatmap,
        0
    )

    # Normalize heatmap
    heatmap = heatmap / (
        np.max(heatmap) + 1e-8
    )

    return heatmap


# =========================================================
# AFFECTED AREA ESTIMATION
# =========================================================

# Estimates lesion spread percentage

def estimate_affected_area(
    heatmap,
    threshold=0.5
):

    # Count infected pixels
    infected_pixels = np.sum(
        heatmap > threshold
    )

    # Total pixels
    total_pixels = (
        heatmap.shape[0]
        * heatmap.shape[1]
    )

    # Percentage calculation
    percentage = (
        infected_pixels / total_pixels
    ) * 100

    return percentage


# =========================================================
# PREDICTION FUNCTION
# =========================================================

# Predicts disease class

def predict(image):

    # Apply preprocessing
    image_tensor = transform(image)

    # Add batch dimension
    image_tensor = (
        image_tensor.unsqueeze(0)
        .to(DEVICE)
    )

    # Disable gradients
    with torch.no_grad():

        # Model prediction
        outputs = model(image_tensor)

        # Convert logits to probabilities
        probs = F.softmax(
            outputs,
            dim=1
        )

        # Get highest probability prediction
        prob, pred = torch.max(
            probs,
            1
        )

    return (
        pred.item(),
        prob.item(),
        probs.cpu().numpy()
    )

# =========================================================
# STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(

    page_title="Apple Leaf Disease Diagnosis",

    layout="centered"
)


# =========================================================
# APPLICATION TITLE
# =========================================================

st.title(
    "🍃 Context-Aware Apple Leaf Diagnosis"
)

st.write(
    "Cross-Attention CNN–Transformer Fusion System"
)


# =========================================================
# IMAGE UPLOAD SECTION
# =========================================================

uploaded_file = st.file_uploader(

    "Upload Leaf Image",

    type=["jpg","png","jpeg"]
)


# =========================================================
# IF IMAGE IS UPLOADED
# =========================================================

if uploaded_file:

    # =====================================================
    # OPEN IMAGE
    # =====================================================

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    # Display uploaded image
    st.image(
        image,
        use_container_width=True
    )

    # =====================================================
    # MODEL PREDICTION
    # =====================================================

    pred, prob, probs = predict(image)

    # Convert class index into disease name
    disease = class_names[pred]

    # =====================================================
    # GRAD-CAM GENERATION
    # =====================================================

    image_tensor = transform(image)

    heatmap = generate_gradcam(
        image_tensor
    )

    # =====================================================
    # AFFECTED AREA ESTIMATION
    # =====================================================

    affected_area = estimate_affected_area(
        heatmap
    )

    # =====================================================
    # CONTEXT-AWARE SEVERITY ESTIMATION
    # =====================================================

    # Healthy leaves do not require severity
    if disease == "Health":

        severity = "Healthy Leaf"

        affected_area = 0

    else:

        # Severity based on lesion spread
        if affected_area < 15:

            severity = "Mild"

        elif affected_area < 40:

            severity = "Moderate"

        else:

            severity = "Severe"

    # =====================================================
    # DISPLAY FINAL RESULTS
    # =====================================================

    st.success(
        f"🧠 Disease: {disease}"
    )

    st.write(
        f"### Prediction Probability: "
        f"{prob*100:.2f}%"
    )

    st.write(
        f"### Affected Area: "
        f"{affected_area:.2f}%"
    )

    st.write(
        f"### Severity: {severity}"
    )

    # =====================================================
    # GRAD-CAM VISUALIZATION
    # =====================================================

    # Resize heatmap
    heatmap_resized = cv2.resize(
        heatmap,
        (224,224)
    )

    # Convert heatmap to uint8
    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    # Apply heatmap color
    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # Convert BGR -> RGB
    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    # Resize original image
    original = np.array(
        image.resize((224,224))
    )

    # Overlay Grad-CAM on original image
    superimposed = cv2.addWeighted(

        original,
        0.6,

        heatmap_color,
        0.4,

        0
    )

    # Display Grad-CAM title
    st.subheader(
        "🔥 Grad-CAM Visualization"
    )

    # Display Grad-CAM image
    st.image(
        superimposed,
        use_container_width=True
    )

    # =====================================================
    # PROBABILITY CHART
    # =====================================================

    df = pd.DataFrame({

        "Class": class_names,

        "Probability": probs.flatten()
    })

    st.subheader(
        "📊 Prediction Probabilities"
    )

    st.bar_chart(
        df.set_index("Class")
    )


# =========================================================
# OVERALL SYSTEM FLOW
# =========================================================

# 1. User uploads apple leaf image
# 2. Image preprocessing is performed
# 3. RFCA extracts local lesion features
# 4. Vision Transformer extracts global features
# 5. Cross attention fuses local + global features
# 6. Disease classification is performed
# 7. Grad-CAM generates lesion heatmap
# 8. Affected area percentage is estimated
# 9. Severity level is assigned
# 10. Final explainable prediction is displayed


# =========================================================
# MAIN RESEARCH CONTRIBUTIONS
# =========================================================

# 1. RFCA Attention-based CNN
# 2. Vision Transformer global learning
# 3. Cross Attention CNN-Transformer Fusion
# 4. Explainable AI using Grad-CAM
# 5. Context-aware severity estimation
# 6. Affected lesion area analysis
# 7. Interactive Streamlit deployment