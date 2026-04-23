import os
import json
import time
from typing import TypedDict, Optional
import vertexai
from vertexai.preview.generative_models import GenerativeModel, Part
from google.oauth2 import service_account
from utils.gcs_manager import GCSManager
from utils.logger import get_run_id

# --- Configuration ---
TRANSFORMED_DIR = "transformed_clips"
if not os.path.exists(TRANSFORMED_DIR):
    os.makedirs(TRANSFORMED_DIR)

# --- State Definition ---
class TransformationState(TypedDict):
    input_video_path: str
    prompt: str
    output_video_path: Optional[str]
    status: str

# --- Helpers ---
def get_veo_model():
    """Initializes Vertex AI Veo model securely."""
    try:
        with open("service_account.json", 'r') as f:
            info = json.load(f)
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        vertexai.init(project=info['project_id'], location="us-central1", credentials=creds)
        
        # Reverting to Veo 3.0 (Stable)
        return GenerativeModel("veo-3.0-generate-001") 
    except Exception as e:
        print(f"Auth Error: {e}")
        return None

def run_transformation_agent(video_path: str, prompt: str):
    """
    Transforms a video clip using Veo based on a text prompt.
    """
    print(f"\n--- [Transformation Agent] Processing '{os.path.basename(video_path)}' ---")
    print(f"Prompt: {prompt}")

    # GCS Handling
    gcs = GCSManager()
    is_gcs_input = video_path.startswith("gs://")
    local_video_path = video_path
    
    if is_gcs_input:
        temp_dir = "temp_downloads_transform"
        os.makedirs(temp_dir, exist_ok=True)
        filename = os.path.basename(video_path)
        if not filename: filename = "downloaded_video.mp4"
        local_video_path = os.path.join(temp_dir, filename)
        
        print(f"Downloading from GCS: {video_path}")
        if not gcs.download_from_uri(video_path, local_video_path):
            print("Failed to download video from GCS.")
            return None

    if not os.path.exists(local_video_path):
        print(f"Error: Input video not found: {local_video_path}")
        return None

    model = get_veo_model()
    if not model:
        print("Failed to load Veo model.")
        return None

    final_uri = None
    output_path = None

    try:
        # Load video bytes
        with open(local_video_path, "rb") as f:
            video_bytes = f.read()
        
        video_part = Part.from_data(data=video_bytes, mime_type="video/mp4")
        
        print("Sending request to Veo (this may take several minutes)...")
        
        # Enhanced Prompting for "Editing"
        full_prompt = (
            f"Video Editing Instruction: {prompt}\n"
            "Requirement: Apply this style/edit while strictly maintaining the original scene composition, "
            "camera movement, and subject action. This is a video-to-video style transfer."
        )
        
        response = model.generate_content([video_part, full_prompt])
        
        base_name = os.path.splitext(os.path.basename(local_video_path))[0]
        safe_prompt = "".join([c for c in prompt if c.isalnum()])[:20]
        output_filename = f"{base_name}_transformed_{safe_prompt}.mp4"
        output_path = os.path.join(TRANSFORMED_DIR, output_filename)

        final_uri = None

        # Attempt to save generated content
        try:
            # 1. Try checking for inline bytes
            if hasattr(response, 'candidates') and response.candidates:
                part = response.candidates[0].content.parts[0]
                
                if hasattr(part, 'inline_data') and part.inline_data:
                    print("Received inline video data. Saving...")
                    with open(output_path, "wb") as f:
                        f.write(part.inline_data.data)
                    print(f"Saved transformed video to: {output_path}")
                    
                    # Upload to GCS
                    run_id = get_run_id()
                    blob_name = f"runs/{run_id}/transformed/{output_filename}"
                    final_uri = gcs.upload_file(output_path, blob_name)
                    if final_uri:
                        print(f"Uploaded transformed video to: {final_uri}")
                    
                # 2. Check for file_data (URI reference)
                elif hasattr(part, 'file_data') and part.file_data:
                    print(f"Received video URI: {part.file_data.file_uri}")
                    final_uri = part.file_data.file_uri
                
            # 3. Check text just in case
            if not final_uri and hasattr(response, 'text') and "gs://" in response.text:
                 final_uri = response.text.strip()
                 
            if not final_uri and os.path.exists(output_path):
                 run_id = get_run_id()
                 blob_name = f"runs/{run_id}/transformed/{output_filename}"
                 final_uri = gcs.upload_file(output_path, blob_name)

        except Exception as save_err:
            print(f"Could not save generated video: {save_err}")
            return None
            
    except Exception as e:
        print(f"Transformation failed: {e}")
        return None
    finally:
        # Cleanup
        if is_gcs_input and os.path.exists(local_video_path):
            try: os.remove(local_video_path)
            except: pass
        if final_uri and os.path.exists(output_path):
             try: os.remove(output_path)
             except: pass

    return final_uri