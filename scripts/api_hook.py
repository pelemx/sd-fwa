import os
import urllib.request
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
import insightface
from modules import script_callbacks, shared

# Define standard paths within the A1111 ecosystem
MODEL_DIR = os.path.join(shared.models_path, "insightface")
SWAPPER_MODEL_PATH = os.path.join(MODEL_DIR, "inswapper_128.onnx")
SWAPPER_URL = "https://github.com/facefusion/facefusion-assets/releases/download/models/inswapper_128.onnx"

# Global lazy-load variables
face_analyzer = None
face_swapper = None

def download_models():
    """Auto-downloads the swap model if missing."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(SWAPPER_MODEL_PATH):
        print("\n[FaceSwap API] Downloading inswapper_128.onnx. This may take a moment...")
        urllib.request.urlretrieve(SWAPPER_URL, SWAPPER_MODEL_PATH)
        print("[FaceSwap API] Download complete.\n")

def initialize_insightface():
    """Loads the models into memory only when the API is first called."""
    global face_analyzer, face_swapper
    if face_analyzer is None:
        download_models()
        print("[FaceSwap API] Loading InsightFace models into memory...")
        
        # Initialize face detection/recognition
        face_analyzer = insightface.app.FaceAnalysis(name='buffalo_l')
        # ctx_id=0 uses GPU if available, falls back to CPU automatically
        face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        
        # Initialize the swapper
        face_swapper = insightface.model_zoo.get_model(SWAPPER_MODEL_PATH, download=False, download_zip=False)
        print("[FaceSwap API] Models loaded. Endpoint Ready.")

def faceswap_api_setup(demo, app: FastAPI):
    """Mounts the custom endpoint to A1111's FastAPI instance."""
    
    @app.post("/api/swap")
    async def process_swap_request(target: UploadFile = File(...), source: UploadFile = File(...)):
        initialize_insightface()

        # Read multipart bytes from the POST request
        target_bytes = await target.read()
        source_bytes = await source.read()

        # Decode bytes directly into OpenCV image arrays
        target_np = np.frombuffer(target_bytes, np.uint8)
        target_img = cv2.imdecode(target_np, cv2.IMREAD_COLOR)

        source_np = np.frombuffer(source_bytes, np.uint8)
        source_img = cv2.imdecode(source_np, cv2.IMREAD_COLOR)

        if target_img is None or source_img is None:
            return Response(status_code=400, content="Invalid image format uploaded.")

        # Extract source face (the face to inject)
        source_faces = face_analyzer.get(source_img)
        if not source_faces:
            return Response(status_code=400, content="No face detected in source image.")
        
        # Sort faces by bounding box size to get the primary face
        source_face = sorted(source_faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)[0]

        # Extract target faces
        target_faces = face_analyzer.get(target_img)
        if not target_faces:
            # If no face is found in the target frame, return the untouched original frame bytes
            _, encoded_img = cv2.imencode('.jpg', target_img)
            return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

        # Perform the swap on all detected faces in the target image
        result_img = target_img.copy()
        for t_face in target_faces:
            result_img = face_swapper.get(result_img, t_face, source_face, paste_back=True)

        # Encode and return as raw JPEG bytes (matching your existing video script requirements)
        _, encoded_img = cv2.imencode('.jpg', result_img)
        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

# Hook into A1111 startup
script_callbacks.on_app_started(faceswap_api_setup)