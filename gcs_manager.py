from google.cloud import storage
from google.oauth2 import service_account
import os
import json
import logging
import subprocess

logger = logging.getLogger("GCSManager")

class GCSManager:
    def __init__(self, bucket_name=None, service_account_file="service_account.json"):
        try:
            if os.path.exists(service_account_file):
                with open(service_account_file) as f:
                    info = json.load(f)
                project_id = info['project_id']
                creds = service_account.Credentials.from_service_account_info(info)
                self.client = storage.Client(credentials=creds, project=project_id)
            elif os.environ.get("GCP_SERVICE_ACCOUNT"):
                # Load from Environment Variable (for Hugging Face Spaces)
                logger.info("Loading credentials from GCP_SERVICE_ACCOUNT environment variable...")
                info = json.loads(os.environ.get("GCP_SERVICE_ACCOUNT"))
                project_id = info['project_id']
                creds = service_account.Credentials.from_service_account_info(info)
                self.client = storage.Client(credentials=creds, project=project_id)
            else:
                # Use Application Default Credentials (ADC) - for Cloud Shell / Vertex AI
                logger.info("service_account.json not found. Using Application Default Credentials...")
                self.client = storage.Client()
                project_id = self.client.project
            
            # Use specific bucket name
            if not bucket_name:
                bucket_name = "lifeandhalf-video-studio"
                
            self.bucket_name = bucket_name
            
            # Check or Create Bucket
            self.bucket = self.client.bucket(bucket_name)
            if not self.bucket.exists():
                logger.info(f"Bucket {bucket_name} not found. Creating...")
                self.bucket.create(location="US")
                logger.info(f"Created new bucket: {bucket_name}")
            else:
                logger.info(f"Connected to existing GCS Bucket: {bucket_name}")
                
        except Exception as e:
            logger.error(f"Failed to connect/create GCS: {e}")
            self.client = None

    def file_exists(self, blob_name):
        """Checks if a file exists in the bucket."""
        if not self.client: return False
        try:
            blob = self.bucket.blob(blob_name)
            return blob.exists()
        except Exception as e:
            logger.error(f"Error checking file existence: {e}")
            return False

    def upload_file(self, source_file_name, destination_blob_name):
        """
        Uploads a file to the bucket using Parallel Composite Uploads for maximum speed.
        """
        if not self.client: return None
        
        target_uri = f"gs://{self.bucket_name}/{destination_blob_name}"
        file_size = os.path.getsize(source_file_name)
        
        # Threshold: Files smaller than 32MB don't need parallelism
        if file_size < 32 * 1024 * 1024:
            try:
                blob = self.bucket.blob(destination_blob_name)
                blob.upload_from_filename(source_file_name, timeout=300)
                logger.info(f"Standard upload complete: {destination_blob_name}")
                return target_uri
            except Exception as e:
                logger.error(f"Standard upload failed: {e}")
                return None

        # PARALLEL UPLOAD STRATEGY
        import math
        from concurrent.futures import ThreadPoolExecutor
        
        logger.info(f"Starting Parallel Upload for {os.path.basename(source_file_name)} ({file_size/1024/1024:.1f} MB)...")
        
        # GCS 'compose' allows max 32 components. 
        # We calculate chunk size to stay within 30 parts (safety margin).
        # Minimum chunk size = 5MB
        min_chunk = 5 * 1024 * 1024
        optimal_chunk = math.ceil(file_size / 30)
        chunk_size = max(min_chunk, optimal_chunk)
        
        chunk_count = math.ceil(file_size / chunk_size)
        logger.info(f"Splitting into {chunk_count} chunks of {chunk_size/1024/1024:.1f} MB. Workers: 8")

        temp_blobs = []
        
        def upload_chunk(start_byte, index):
            """Reads a specific chunk and uploads it as a temp blob."""
            part_name = f"{destination_blob_name}.part{index:03d}"
            part_blob = self.bucket.blob(part_name)
            
            # Read specific bytes
            with open(source_file_name, 'rb') as f:
                f.seek(start_byte)
                data = f.read(chunk_size)
            
            # Retry logic for individual chunks
            for attempt in range(3):
                try:
                    part_blob.upload_from_string(data, content_type="application/octet-stream")
                    return part_blob
                except Exception as e:
                    if attempt == 2: raise e
            return None

        try:
            # Upload parts in parallel
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = []
                for i in range(chunk_count):
                    start = i * chunk_size
                    futures.append(executor.submit(upload_chunk, start, i))
                
                # Collect results (this waits for all uploads)
                for f in futures:
                    temp_blobs.append(f.result())
            
            # Compose parts into final file
            logger.info("Chunks uploaded. Composing final file on GCS...")
            final_blob = self.bucket.blob(destination_blob_name)
            final_blob.compose(temp_blobs)
            
            logger.info(f"Parallel upload successful: {target_uri}")
            
            # Cleanup temp parts (async to not block return)
            # We just launch and forget or do it quickly
            try:
                with ThreadPoolExecutor(max_workers=4) as cleanup_exec:
                    for b in temp_blobs:
                        cleanup_exec.submit(b.delete)
            except:
                pass # Cleanup failure shouldn't stop flow
                
            return target_uri
            
        except Exception as e:
            logger.error(f"Parallel upload failed: {e}")
            # Try cleanup
            try:
                for b in temp_blobs: b.delete()
            except: pass
            return None

    def download_file(self, source_blob_name, destination_file_name):
        """Downloads a blob from the bucket."""
        if not self.client: return None
        
        try:
            blob = self.bucket.blob(source_blob_name)
            blob.download_to_filename(destination_file_name)
            logger.info(f"Blob {source_blob_name} downloaded to {destination_file_name}.")
            return destination_file_name
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return None

    def download_from_uri(self, gcs_uri, destination_file_name):
        """Downloads a file directly from a gs:// URI."""
        if not self.client: return None
        
        try:
            if not gcs_uri.startswith("gs://"):
                logger.error(f"Invalid GCS URI: {gcs_uri}")
                return None
                
            parts = gcs_uri[5:].split("/", 1)
            bucket_name = parts[0]
            blob_name = parts[1]
            
            # Create a client for the specific bucket in the URI
            bucket = self.client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            blob.download_to_filename(destination_file_name)
            logger.info(f"Downloaded {gcs_uri} to {destination_file_name}")
            return destination_file_name
        except Exception as e:
            logger.error(f"Download from URI failed: {e}")
            return None

    def list_files(self, prefix=None):
        """Lists all the blobs in the bucket that begin with the prefix."""
        if not self.client: return []
        return list(self.client.list_blobs(self.bucket_name, prefix=prefix))

    def generate_signed_url(self, gcs_uri, expiration=3600):
        """Generates a signed URL for a GCS object."""
        if not self.client: return None
        try:
            if not gcs_uri.startswith("gs://"): return None
            
            parts = gcs_uri[5:].split("/", 1)
            bucket_name = parts[0]
            blob_name = parts[1]
            
            bucket = self.client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            
            url = blob.generate_signed_url(
                version="v4",
                expiration=expiration,
                method="GET"
            )
            return url
        except Exception as e:
            logger.error(f"Signed URL generation failed: {e}")
            return None
