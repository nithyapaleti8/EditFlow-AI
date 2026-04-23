import os
import subprocess
import logging
import time
import vertexai
from video_agents.transformation_agent import run_transformation_agent
from utils.gcs_manager import GCSManager
from utils.transcoder_manager import TranscoderManager
from utils.logger import get_run_id

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AIEditorAgent")

class AIEditorAgent:
    def __init__(self, output_dir="edited_videos"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        self.gcs = GCSManager()
        self.tm = TranscoderManager()

    def apply_edits(self, video_path: str, brightness: float = 0.0, contrast: float = 1.0, saturation: float = 1.0, style_prompt: str = None) -> str:
        """
        Applies AI style transfer via Veo (primary) or Cloud Transcoder adjustments (standard).
        """
        current_video = video_path
        
        # --- PRE-PROCESS PROMPT FOR CLOUD NATIVE FILTERS ---
        if style_prompt:
            p = style_prompt.lower().strip()
            if any(x in p for x in ["black and white", "b&w", "grayscale", "monochrome"]):
                logger.info("Detected 'Black and White' intent. Using Cloud Transcoder (Saturation=0).")
                saturation = 0.0
                style_prompt = None # Handled via Transcoder

        # 1. TRY VEO FOR COMPLEX STYLES
        if style_prompt and style_prompt.strip():
            logger.info(f"REQUESTING AI TRANSFORMATION (VEO): {style_prompt}")
            try:
                result_uri = run_transformation_agent(current_video, style_prompt)
                if result_uri:
                     if os.path.exists(result_uri):
                         current_video = result_uri
                         logger.info(f"Veo Transformation Successful: {current_video}")
                     elif result_uri.startswith("gs://"):
                         logger.info("Downloading AI result for further adjustments...")
                         local_ai_path = os.path.join(self.output_dir, f"ai_temp_{int(time.time())}.mp4")
                         if self.gcs.download_from_uri(result_uri, local_ai_path):
                             current_video = local_ai_path
                             logger.info(f"Veo Download Successful: {current_video}")
                         else:
                             logger.error("Failed to download Veo output.")
                             raise Exception("Failed to download Veo output video.")
                else:
                    logger.warning("Veo returned no result URI.")
                    raise Exception("AI Style Transfer failed to generate a video. (Model returned no result)")
            except Exception as e:
                logger.error(f"Veo AI Critical Failure: {e}")
                raise Exception(f"AI Transformation Error: {e}")

        # 2. Cloud Transcoder Execution for B/C/S
        if abs(brightness - 0.0) > 0.001 or abs(contrast - 1.0) > 0.001 or abs(saturation - 1.0) > 0.001:
            logger.info(f"Applying Cloud Transcoder adjustments: Brightness={brightness}, Contrast={contrast}, Saturation={saturation}")
            
            run_id = get_run_id()
            output_filename = f"edited_{int(time.time())}_{os.path.basename(current_video)}"
            output_path = os.path.join(self.output_dir, output_filename)
            
            # 1. Ensure Input on GCS
            input_uri = current_video
            if not input_uri.startswith("gs://"):
                blob_name = f"runs/{run_id}/editor_source/{os.path.basename(current_video)}"
                input_uri = self.gcs.upload_file(current_video, blob_name)
            
            if input_uri:
                # 2. Submit Job
                output_blob = f"runs/{run_id}/editor_out/{output_filename}"
                output_uri = f"gs://{self.gcs.bucket_name}/{output_blob}"
                
                job_name = self.tm.apply_color_corrections(
                    input_uri, output_uri, 
                    brightness=brightness, 
                    contrast=contrast, 
                    saturation=saturation
                )
                
                if job_name:
                    success, error_msg = self.tm.wait_for_job(job_name)
                    if success:
                        # 3. Download Result
                        logger.info("Downloading edited video...")
                        if self.gcs.download_from_uri(output_uri, output_path):
                            current_video = output_path
                            logger.info(f"Transcoder Edit Successful: {current_video}")
                        else:
                            logger.error("Failed to download edited video.")
                    else:
                        logger.error(f"Transcoder job failed: {error_msg}")
            else:
                logger.error("Failed to upload video to GCS for editing.")
        else:
            logger.info("No Transcoder adjustments needed (values are default).")

        return current_video
