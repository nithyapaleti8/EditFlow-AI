import os
import uuid
import time
from typing import List, Dict

# Try to import Enterprise Utils
try:
    from utils.gcs_manager import GCSManager
    from utils.transcoder_manager import TranscoderManager
except ImportError:
    GCSManager = None
    TranscoderManager = None

class TimelineAgent:
    def __init__(self):
        self.output_base = "temp_uploads/timeline_frames"
        os.makedirs(self.output_base, exist_ok=True)
        self.gcs = GCSManager() if GCSManager else None
        self.tm = TranscoderManager() if TranscoderManager else None

    def extract_frames(self, video_path: str, session_id: str, interval: int = 1) -> List[str]:
        """
        Extracts frames from a video using Cloud Transcoder.
        Returns a list of relative paths to the extracted images.
        """
        if not os.path.exists(video_path):
            print(f"Error: Video file not found at {video_path}")
            return []

        # Create session-specific output directory
        output_dir = os.path.join(self.output_base, session_id)
        os.makedirs(output_dir, exist_ok=True)

        # clear existing frames if any
        for f in os.listdir(output_dir):
            os.remove(os.path.join(output_dir, f))

        frames = []
        
        # --- CLOUD TRANSCODER PATH (REQUIRED) ---
        if self.gcs and self.tm:
            try:
                print(f"TimelineAgent: Attempting Cloud Transcoder extraction for {video_path}")
                filename = os.path.basename(video_path)
                gcs_source_uri = f"gs://{self.gcs.bucket_name}/timeline/source/{filename}"
                
                # 1. Upload if needed
                if not self.gcs.file_exists(f"timeline/source/{filename}"):
                     self.gcs.upload_file(video_path, f"timeline/source/{filename}")
                
                # 2. Define Output URI (Must be a directory)
                gcs_output_dir = f"gs://{self.gcs.bucket_name}/timeline/output/{session_id}/"
                
                # 3. Submit Job
                job_name = self.tm.extract_frames_to_gcs(
                    input_uri=gcs_source_uri,
                    output_uri_dir=gcs_output_dir,
                    interval_seconds=interval
                )
                
                if job_name:
                    success, error_msg = self.tm.wait_for_job(job_name)
                    if success:
                        # 4. Download Results
                        blobs = self.gcs.list_files(prefix=f"timeline/output/{session_id}/")
                        
                        for blob in blobs:
                            if blob.name.endswith('.jpeg') or blob.name.endswith('.jpg'):
                                local_path = os.path.join(output_dir, os.path.basename(blob.name))
                                blob.download_to_filename(local_path)
                                frames.append(f"/timeline_frames/{session_id}/{os.path.basename(blob.name)}")
                        
                        if frames:
                            print(f"Cloud Extraction success: {len(frames)} frames.")
                            return frames
                        else:
                            print("Job succeeded but no frames found in GCS output.")
                    else:
                        print(f"Transcoder job failed: {error_msg}")
                        
            except Exception as e:
                print(f"Cloud Timeline Extraction failed: {e}")
        else:
            print("Error: Cloud tools (GCS/Transcoder) not available. Cannot extract timeline frames.")

        return []

    def get_frame_directory(self, session_id: str) -> str:
        return os.path.join(self.output_base, session_id)
