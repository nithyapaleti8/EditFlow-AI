import os
import json
import base64
import shutil
import time
import uuid
import vertexai
from vertexai.preview.generative_models import GenerativeModel, Part
from google.oauth2 import service_account

# Try to import Enterprise Utils
try:
    from utils.gcs_manager import GCSManager
    from utils.transcoder_manager import TranscoderManager
except ImportError:
    GCSManager = None
    TranscoderManager = None

# --- Configuration ---
TEMP_DIR = "temp_ranking_frames"
OUTPUT_DIR = "best_frames"
if not os.path.exists(TEMP_DIR): os.makedirs(TEMP_DIR)
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# --- QuickSort Algorithm ---
def quicksort(frames):
    """
    Standard QuickSort algorithm implementation to sort frames by score (Descending).
    Frames are dictionaries: {'file': str, 'score': int, 'timestamp': str}
    """
    if len(frames) <= 1:
        return frames
    else:
        pivot = frames[0]
        # Sort Descending (Higher score is "less than" in sorting logic for best-first)
        less_than_pivot = [x for x in frames[1:] if x['score'] <= pivot['score']]
        greater_than_pivot = [x for x in frames[1:] if x['score'] > pivot['score']]
        
        # Construct: [High Scores] + [Pivot] + [Low Scores]
        return quicksort(greater_than_pivot) + [pivot] + quicksort(less_than_pivot)

# --- AI Scorer ---
def get_model():
    # Helper to init Vertex AI model
    project_id = None
    creds = None
    
    # Try Environment Variable First
    if os.environ.get("GCP_SERVICE_ACCOUNT"):
        info = json.loads(os.environ.get("GCP_SERVICE_ACCOUNT"))
        project_id = info['project_id']
        creds = service_account.Credentials.from_service_account_info(info)
    # Try Local File
    elif os.path.exists("service_account.json"):
        with open("service_account.json", 'r') as f:
            info = json.load(f)
        project_id = info['project_id']
        creds = service_account.Credentials.from_service_account_info(info)
    
    if project_id:
        vertexai.init(project=project_id, location="us-central1", credentials=creds)
        for name in ["gemini-2.5-flash-image", "gemini-1.5-flash"]:
            try:
                return GenerativeModel(name)
            except Exception:
                continue
        return GenerativeModel("gemini-2.5-flash-image")
    return None

def score_frame(model, frame_path, query):
    """
    Uses Gemini to rate a frame 0-100 based on the query with strict identification.
    """
    try:
        with open(frame_path, "rb") as f:
            image_bytes = f.read()
        
        # Create Image Part
        image_part = Part.from_data(data=image_bytes, mime_type="image/jpeg")
        
        prompt = f"""
        You are an expert video analyst. Analyze this frame carefully.
        User Search Query: "{query}"
        
        TASK:
        1. Identify SUBJECT: Who is in the frame? (Gender, Age, Ethnicity, Clothing).
        2. Identify ACTION: What are they doing exactly?
        3. Match Query: Does the SUBJECT and ACTION match the User Search Query?
        
        SCORING RULES:
        - If the SUBJECT (e.g. Man vs Woman) is wrong: Score = 0.
        - If the ACTION (e.g. Exercising vs Standing) is wrong: Score = 0.
        - If it's a perfect match but blurry: Score = 50.
        - If it's a perfect match and high quality: Score = 100.
        
        Return ONLY a JSON object: {{"score": integer, "reasoning": "short string"}}
        """
        
        response = model.generate_content([prompt, image_part])
        text = response.text.strip()
        
        # Parse JSON from response
        if text.startswith("```json"): 
            text = text[7:-3]
        elif text.startswith("```"):
            text = text[3:-3]
            
        data = json.loads(text)
        return int(data.get("score", 0))
    except Exception as e:
        print(f"Scoring failed for {frame_path}: {e}")
        return 0

# --- Main Logic ---
def process_video(video_path, query):
    print(f"\n--- Frame Ranking Agent (QuickSort) ---")
    print(f"Target: {video_path}")
    print(f"Query: {query}")
    
    # Initialize Cloud Tools
    gcs = GCSManager() if GCSManager else None
    tm = TranscoderManager() if TranscoderManager else None
    
    candidates = []
    
    # 1. Extraction Phase (Cloud Transcoder)
    if gcs and tm:
        print("\n[Phase 1] Extracting Candidate Frames (Cloud)...")
        try:
            filename = os.path.basename(video_path)
            session_id = str(uuid.uuid4())[:8]
            
            # Upload if needed
            gcs_source_uri = f"gs://{gcs.bucket_name}/ranking/source/{filename}"
            if not gcs.file_exists(f"ranking/source/{filename}"):
                gcs.upload_file(video_path, f"ranking/source/{filename}")
            
            # Submit Extraction Job
            gcs_output_dir = f"gs://{gcs.bucket_name}/ranking/output/{session_id}/"
            # 1 frame every 1 second
            job_name = tm.extract_frames_to_gcs(gcs_source_uri, gcs_output_dir, interval_seconds=1)
            
            if job_name and tm.wait_for_job(job_name):
                # Download Results
                blobs = gcs.list_files(prefix=f"ranking/output/{session_id}/")
                for blob in blobs:
                    if blob.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        local_name = os.path.basename(blob.name)
                        local_path = os.path.join(TEMP_DIR, local_name)
                        blob.download_to_filename(local_path)
                        
                        candidates.append({
                            "file": local_name,
                            "path": local_path,
                            "timestamp": local_name, # Approximation
                            "score": 0
                        })
                print(f"Cloud extraction complete. {len(candidates)} frames found.")
            else:
                print("Cloud extraction job failed.")
                
        except Exception as e:
            print(f"Cloud extraction error: {e}")
    else:
        print("Error: Cloud tools (GCS/Transcoder) not available. Cannot run without OpenCV.")
        return []

    if not candidates:
        print("No candidates found. Exiting.")
        return []
    
    # 2. Scoring Phase
    print("\n[Phase 2] AI Scoring (Gemini 2.0)...")
    model = get_model()
    
    if not model:
        print("Error: Could not initialize AI model.")
        return []
    
    # Optimization: Process only a subset if too many frames (save time/cost)
    # candidates = candidates[:20] 
    
    for i, candidate in enumerate(candidates):
        score = score_frame(model, candidate['path'], query)
        candidate['score'] = score
        print(f"[{i+1}/{len(candidates)}] {candidate['timestamp']} -> Score: {score}")

    # 3. Sorting Phase (QuickSort)
    print("\n[Phase 3] Applying QuickSort Algorithm...")
    sorted_frames = quicksort(candidates)
    
    print("\n--- Ranking Results ---")
    for rank, frame in enumerate(sorted_frames[:5]):
        print(f"Rank #{rank+1}: Score {frame['score']} (File: {frame['file']})")
        
    # 4. Save Top 5
    print("\n[Phase 4] Saving Top 5 Frames...")
    saved_paths = []
    for i, frame in enumerate(sorted_frames[:5]):
        new_name = f"Rank{i+1}_Score{frame['score']}_{frame['file']}"
        dest = os.path.join(OUTPUT_DIR, new_name)
        shutil.copy(frame['path'], dest)
        print(f"Saved: {dest}")
        saved_paths.append(dest)

    # Cleanup
    # shutil.rmtree(TEMP_DIR)
    print("\nDone.")
    return saved_paths

if __name__ == "__main__":
    pass
