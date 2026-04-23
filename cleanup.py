import os
import time
import shutil
import logging
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger("CleanupManager")

# Config: Directories to clean
DIRS_TO_CLEAN = [
    "temp_uploads",
    "outputs",
    "segmented_clips",
    "extracted_frames",
    "best_frames",
    "temp_ranking_frames",
    "temp_downloads",
    "timeline_frames"
]

MAX_AGE_SECONDS = 3600  # 1 Hour (Adjust as needed)
# On Render Free Tier, ephemeral disk is cleared on restart, so 1hr is generous.

def cleanup_job():
    logger.info(f"Running Scheduled Cleanup Job (Older than {MAX_AGE_SECONDS}s)...")
    
    now = time.time()
    count = 0
    size_freed = 0
    
    for directory in DIRS_TO_CLEAN:
        if not os.path.exists(directory): continue
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    # Check age
                    stat = os.stat(file_path)
                    age = now - stat.st_mtime
                    
                    if age > MAX_AGE_SECONDS:
                        size_freed += stat.st_size
                        os.remove(file_path)
                        count += 1
                        
                except Exception as e:
                    logger.warning(f"Failed to delete {file_path}: {e}")
            
            # Remove empty directories inside (except root ones)
            for d in dirs:
                dir_path = os.path.join(root, d)
                try:
                    if not os.listdir(dir_path):
                        os.rmdir(dir_path)
                except: pass

    logger.info(f"Cleanup Complete: Removed {count} files. Freed {size_freed / 1024 / 1024:.2f} MB.")

def start_scheduler():
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        func=cleanup_job,
        trigger=IntervalTrigger(minutes=30), # Run every 30 mins
        id='cleanup_job',
        name='Cleanup temporary files',
        replace_existing=True)
    scheduler.start()
    logger.info("Cleanup Scheduler Started (Interval: 30 mins).")
