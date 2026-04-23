import os
import glob
import time
from utils.logger import setup_logger, get_run_id
from utils.gcs_manager import GCSManager
from utils.transcoder_manager import TranscoderManager

# Initialize Logger
logger = setup_logger("ImageToVideoAgent")

def run_image_to_video_agent(image_folder: str, duration: float = 3.0):
    """
    Converts a folder of images into a video slideshow using Cloud Transcoder.
    """
    print(f"\n--- [ImageToVideo Agent] Processing images from: {image_folder} via Cloud Transcoder ---")
    
    if not os.path.exists(image_folder):
        logger.error(f"Image folder not found: {image_folder}")
        return None

    # Get all images
    images = sorted(
        glob.glob(os.path.join(image_folder, "*.jpg")) + 
        glob.glob(os.path.join(image_folder, "*.png")) + 
        glob.glob(os.path.join(image_folder, "*.jpeg"))
    )
             
    if not images:
        logger.warning("No images found to process.")
        return None
        
    logger.info(f"Found {len(images)} images. Uploading to GCS...")
    
    gcs = GCSManager()
    tm = TranscoderManager()
    run_id = get_run_id()
    
    image_uris = []
    for img_path in images:
        blob_name = f"runs/{run_id}/slideshow_source/{os.path.basename(img_path)}"
        uri = gcs.upload_file(img_path, blob_name)
        if uri:
            image_uris.append(uri)
            
    if not image_uris:
        logger.error("Failed to upload images to GCS.")
        return None

    output_filename = f"slideshow_{int(time.time())}.mp4"
    output_blob = f"runs/{run_id}/outputs/{output_filename}"
    output_uri = f"gs://{gcs.bucket_name}/{output_blob}"
    
    print(f"Submitting Slideshow Job to Cloud Transcoder for {len(image_uris)} images...")
    
    try:
        job_name = tm.create_slideshow(image_uris, output_uri, duration_per_image=duration)
        if job_name:
            success, error_msg = tm.wait_for_job(job_name)
            if success:
                print(f"Slideshow created successfully: {output_uri}")
                return output_uri
            else:
                logger.error(f"Transcoder slideshow job failed: {error_msg}")
        else:
            logger.error("Failed to submit Transcoder slideshow job.")
    except Exception as e:
        logger.error(f"Transcoder slideshow failed: {e}")
        
    return None


if __name__ == "__main__":
    run_image_to_video_agent("extracted_frames")

if __name__ == "__main__":
    run_image_to_video_agent("extracted_frames")
