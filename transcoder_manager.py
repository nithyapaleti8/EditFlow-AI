from google.cloud.video import transcoder_v1
from google.cloud.video.transcoder_v1.services.transcoder_service import TranscoderServiceClient
from google.oauth2 import service_account
import os
import json
import logging
import time
import struct

logger = logging.getLogger("TranscoderManager")


# ─────────────────────────────────────────────────────────────────────────────
# MP4 duration parser – reads first 32 KB, locates mvhd atom
# ─────────────────────────────────────────────────────────────────────────────
def _parse_mp4_duration(data: bytes):
    """
    Parse first 128KB of an MP4 to find the mvhd (Movie Header) atom.
    Returns float seconds or None.
    """
    try:
        i = 0
        while i + 8 <= len(data):
            box_size = struct.unpack(">I", data[i:i+4])[0]
            box_type = data[i+4:i+8].decode("latin-1", errors="ignore")
            if box_size < 8:
                break
            if box_type == "mvhd" and i + 8 < len(data):
                version = data[i+8]
                if version == 0 and i + 28 <= len(data):
                    timescale = struct.unpack(">I", data[i+20:i+24])[0]
                    duration  = struct.unpack(">I", data[i+24:i+28])[0]
                elif version == 1 and i + 40 <= len(data):
                    timescale = struct.unpack(">I", data[i+28:i+32])[0]
                    duration  = struct.unpack(">Q", data[i+32:i+40])[0]
                else:
                    return None
                if timescale > 0:
                    return float(duration) / float(timescale)
            i += box_size
    except Exception:
        pass
    return None


class TranscoderManager:
    def __init__(self, location="us-central1", service_account_file="service_account.json"):
        self.location   = location
        self.project_id = None
        self.client     = None

        try:
            if os.path.exists(service_account_file):
                with open(service_account_file) as f:
                    info = json.load(f)
                self.project_id = info['project_id']
                creds = service_account.Credentials.from_service_account_info(info)
                self.client = TranscoderServiceClient(credentials=creds)
            elif os.environ.get("GCP_SERVICE_ACCOUNT"):
                logger.info("Loading credentials from GCP_SERVICE_ACCOUNT...")
                info = json.loads(os.environ["GCP_SERVICE_ACCOUNT"])
                self.project_id = info['project_id']
                creds = service_account.Credentials.from_service_account_info(info)
                self.client = TranscoderServiceClient(credentials=creds)
            else:
                logger.info("Using Application Default Credentials...")
                self.client = TranscoderServiceClient()
                import google.auth
                _, self.project_id = google.auth.default()

            self.parent = f"projects/{self.project_id}/locations/{self.location}"
            logger.info(f"TranscoderManager initialized for {self.parent}")
        except Exception as e:
            logger.error(f"Failed to init TranscoderManager: {e}")
            self.client = None

    # ─────────────────────────────────────────────────────────────────────────
    # Duration probe – download first 32 KB from GCS, parse MP4 header
    # Prevents endTimeOffset > video_duration Transcoder errors
    # ─────────────────────────────────────────────────────────────────────────
    def get_video_duration(self, gcs_uri: str):
        """
        Returns actual video duration (float seconds) by reading the MP4 moov/mvhd
        header from GCS (downloads only first 128 KB — very fast, ~100ms).
        Returns None if it cannot be determined.
        """
        try:
            from google.cloud import storage as gcs_storage

            creds   = None
            project = None
            if os.path.exists("service_account.json"):
                with open("service_account.json") as f:
                    info = json.load(f)
                creds   = service_account.Credentials.from_service_account_info(info)
                project = info["project_id"]
            elif os.environ.get("GCP_SERVICE_ACCOUNT"):
                info    = json.loads(os.environ["GCP_SERVICE_ACCOUNT"])
                creds   = service_account.Credentials.from_service_account_info(info)
                project = info["project_id"]

            client = gcs_storage.Client(credentials=creds, project=project)

            without_prefix          = gcs_uri[5:]  # strip "gs://"
            bucket_name, blob_path  = without_prefix.split("/", 1)
            blob = client.bucket(bucket_name).blob(blob_path)

            first_bytes = blob.download_as_bytes(start=0, end=131072) # Download 128KB to find mvhd
            duration    = _parse_mp4_duration(first_bytes)
            if duration and duration > 0:
                logger.info(f"Duration probe (start): {duration:.3f}s for {os.path.basename(gcs_uri)}")
                return duration
                
            # Fallback: Many mobile videos put the moov atom at the very end of the file.
            blob.reload()
            if blob.size and blob.size > 131072:
                logger.info("Probe missed start of file. Checking end of file...")
                last_bytes = blob.download_as_bytes(start=blob.size - 131072, end=blob.size)
                duration   = _parse_mp4_duration(last_bytes)
                if duration and duration > 0:
                    logger.info(f"Duration probe (end): {duration:.3f}s for {os.path.basename(gcs_uri)}")
                    return duration
        except Exception as e:
            logger.warning(f"Duration probe failed for {gcs_uri}: {e}")
        return None

    def _prepare_output_config(self, output_uri, explicit_filename=None):
        if explicit_filename:
            if not output_uri.endswith("/"): output_uri += "/"
            return output_uri, explicit_filename
        if output_uri.endswith("/"):
            return output_uri, "sd"
        filename  = os.path.basename(output_uri)
        key       = os.path.splitext(filename)[0]
        directory = os.path.dirname(output_uri) + "/"
        return directory, key

    def submit_job(self, input_uri, output_uri, config):
        if not self.client:
            logger.error("Transcoder client not initialized.")
            return None
        job = transcoder_v1.Job()
        if input_uri:
            job.input_uri = input_uri
        job.output_uri = output_uri
        job.config     = config
        try:
            response = self.client.create_job(parent=self.parent, job=job)
            logger.info(f"Job started: {response.name}")
            return response.name
        except Exception as e:
            logger.error(f"Failed to submit job: {e}")
            return None

    def wait_for_job(self, job_name, timeout_seconds=600):
        if not self.client:
            return False, "No Transcoder client initialized."
        logger.info(f"Waiting for job {job_name} (timeout {timeout_seconds}s)...")
        start_time = time.time()
        while True:
            if time.time() - start_time > timeout_seconds:
                return False, "Job timed out after 10 minutes."
            
            job   = self.client.get_job(name=job_name)
            state = job.state
            if state == transcoder_v1.Job.ProcessingState.SUCCEEDED:
                logger.info("Job succeeded.")
                return True, None
            elif state == transcoder_v1.Job.ProcessingState.FAILED:
                err_msg = job.error.message if job.error else "Unknown Transcoder error"
                logger.error(f"Job failed: {err_msg}")
                return False, err_msg
            time.sleep(2)

    def simple_encode(self, input_uri, output_uri):
        job_output_uri, key_name = self._prepare_output_config(output_uri)
        config = transcoder_v1.JobConfig(
            elementary_streams=[
                transcoder_v1.ElementaryStream(
                    key="video_stream",
                    video_stream=transcoder_v1.VideoStream(
                        h264=transcoder_v1.VideoStream.H264CodecSettings(
                            bitrate_bps=5000000, frame_rate=30,
                            height_pixels=0, width_pixels=0))),
                transcoder_v1.ElementaryStream(
                    key="audio_stream",
                    audio_stream=transcoder_v1.AudioStream(codec="aac", bitrate_bps=64000)),
            ],
            mux_streams=[transcoder_v1.MuxStream(
                key=key_name, container="mp4",
                elementary_streams=["video_stream", "audio_stream"])])
        return self.submit_job(input_uri, job_output_uri, config)

    # ─────────────────────────────────────────────────────────────────────────
    # cut_segment – with mandatory end-time clamping
    # THIS FIXES: "endTimeOffset is Xs, expected <= minimum duration of inputs"
    # ─────────────────────────────────────────────────────────────────────────
    def cut_segment(self, input_uri: str, output_uri: str,
                    start_time_offset: str, end_time_offset: str,
                    video_duration: float = None):
        """
        Cut a precise subclip from video.

        video_duration (float, seconds): if provided, end_time_offset is
        clamped to (video_duration - 0.1s) so Transcoder never receives an
        endTimeOffset that exceeds the actual clip length.

        Returns job_name or None if the segment is invalid.
        """
        def _sec(s: str) -> float:
            return float(s.rstrip("s"))

        start_sec = _sec(start_time_offset)
        end_sec   = _sec(end_time_offset)

        # Clamp end to actual video length
        if video_duration and video_duration > 0:
            safe_end = video_duration - 0.1   # 100 ms safety margin
            if end_sec > safe_end:
                logger.warning(
                    f"cut_segment: clamping end {end_sec:.3f}s -> {safe_end:.3f}s "
                    f"(video={video_duration:.3f}s)")
                end_sec = safe_end

        # Guard: start must be inside video
        if video_duration and start_sec >= (video_duration - 0.5):
            logger.error(
                f"cut_segment: start {start_sec:.3f}s >= video end "
                f"({video_duration:.3f}s). Skipping.")
            return None

        # Guard: start < end
        if start_sec >= end_sec:
            logger.error(
                f"cut_segment: start {start_sec:.3f}s >= end {end_sec:.3f}s. Skipping.")
            return None

        # Enforce Transcoder minimum clip length (1.5s)
        MIN_DUR = 1.5
        if (end_sec - start_sec) < MIN_DUR:
            mid       = (start_sec + end_sec) / 2.0
            start_sec = max(0.0, mid - MIN_DUR / 2.0)
            end_sec   = start_sec + MIN_DUR
            if video_duration:
                end_sec = min(end_sec, video_duration - 0.1)
            logger.warning(f"cut_segment: padded to [{start_sec:.3f}s, {end_sec:.3f}s]")

        start_str = f"{start_sec:.3f}s"
        end_str   = f"{end_sec:.3f}s"
        logger.info(
            f"cut_segment [{start_str} -> {end_str}] | "
            f"dur={end_sec-start_sec:.1f}s | {os.path.basename(input_uri)}")

        job_output_uri, key_name = self._prepare_output_config(output_uri)
        config = transcoder_v1.JobConfig(
            inputs=[transcoder_v1.Input(key="input0", uri=input_uri)],
            edit_list=[transcoder_v1.EditAtom(
                key="atom0", inputs=["input0"],
                start_time_offset=start_str,
                end_time_offset=end_str)],
            elementary_streams=[
                transcoder_v1.ElementaryStream(
                    key="video_stream",
                    video_stream=transcoder_v1.VideoStream(
                        h264=transcoder_v1.VideoStream.H264CodecSettings(
                            bitrate_bps=5000000, frame_rate=30,
                            height_pixels=0, width_pixels=0))),
                transcoder_v1.ElementaryStream(
                    key="audio_stream",
                    audio_stream=transcoder_v1.AudioStream(codec="aac", bitrate_bps=64000)),
            ],
            mux_streams=[transcoder_v1.MuxStream(
                key=key_name, container="mp4",
                elementary_streams=["video_stream", "audio_stream"])])
        return self.submit_job("", job_output_uri, config)

    def apply_studio_effects(self, input_uri, output_uri, brightness=0.0,
                              contrast=1.0, saturation=1.0, overlays_config=None,
                              crop_config=None, target_width=1920, target_height=1080,
                              audio_settings=None):
        """
        Comprehensive Studio Render.
        audio_settings: {mute: bool, replacement_uri: str, volume: float}
        """
        job_output_uri, key_name = self._prepare_output_config(output_uri)

        audio_cfg       = audio_settings or {}
        mute_audio      = bool(audio_cfg.get("mute", False))
        replacement_uri = audio_cfg.get("replacement_uri")
        audio_volume    = float(audio_cfg.get("volume", 1.0))

        preprocessing = transcoder_v1.PreprocessingConfig(
            color=transcoder_v1.PreprocessingConfig.Color(
                brightness=brightness,
                contrast=contrast - 1.0,
                saturation=saturation - 1.0))

        if crop_config:
            preprocessing.crop = transcoder_v1.PreprocessingConfig.Crop(
                top_pixels=int(crop_config.get("top", 0)),
                bottom_pixels=int(crop_config.get("bottom", 0)),
                left_pixels=int(crop_config.get("left", 0)),
                right_pixels=int(crop_config.get("right", 0)))

        inputs = [transcoder_v1.Input(
            key="input0", uri=input_uri, preprocessing_config=preprocessing)]

        if replacement_uri and not mute_audio:
            inputs.append(transcoder_v1.Input(key="audio_input", uri=replacement_uri))

        overlays = []
        if overlays_config:
            for i, cfg in enumerate(overlays_config):
                inputs.append(transcoder_v1.Input(key=f"overlay_{i}", uri=cfg["uri"]))
                lx = float(cfg.get("x", 50)) / 100.0
                ly = float(cfg.get("y", 50)) / 100.0
                ls = float(cfg.get("size", 20)) / 100.0
                overlays.append(transcoder_v1.Overlay(
                    animations=[transcoder_v1.Overlay.Animation(
                        animation_static=transcoder_v1.Overlay.AnimationStatic(
                            xy=transcoder_v1.Overlay.NormalizedCoordinate(x=lx, y=ly),
                            start_time_offset="0s"))],
                    image=transcoder_v1.Overlay.Image(
                        uri=cfg["uri"],
                        resolution=transcoder_v1.Overlay.NormalizedCoordinate(x=ls, y=0.0))))

        elementary_streams = [
            transcoder_v1.ElementaryStream(
                key="video_stream",
                video_stream=transcoder_v1.VideoStream(
                    h264=transcoder_v1.VideoStream.H264CodecSettings(
                        bitrate_bps=6000000, frame_rate=30,
                        height_pixels=target_height, width_pixels=target_width)))]
        mux_elementary = ["video_stream"]

        if not mute_audio:
            # Let Google Cloud Transcoder handle the mapping automatically from the EditAtom.
            # This completely avoids the "Index 0 is video track" error.
            aud = transcoder_v1.AudioStream(
                codec="aac", bitrate_bps=128000,
                channel_count=2, sample_rate_hertz=44100
            )
            elementary_streams.append(
                transcoder_v1.ElementaryStream(key="audio_stream", audio_stream=aud))
            mux_elementary.append("audio_stream")

        edit_inputs = ["input0"]
        if replacement_uri and not mute_audio:
            edit_inputs.append("audio_input")

        config = transcoder_v1.JobConfig(
            inputs=inputs,
            edit_list=[transcoder_v1.EditAtom(
                key="atom0", inputs=edit_inputs, start_time_offset="0s")],
            overlays=overlays,
            elementary_streams=elementary_streams,
            mux_streams=[transcoder_v1.MuxStream(
                key=key_name, container="mp4", elementary_streams=mux_elementary)])
        return self.submit_job("", job_output_uri, config)

    def extract_frames_to_gcs(self, input_uri, output_uri_dir, interval_seconds=1):
        if not output_uri_dir.endswith("/"):
            output_uri_dir += "/"
        config = transcoder_v1.JobConfig(
            inputs=[transcoder_v1.Input(key="input0", uri=input_uri)],
            edit_list=[transcoder_v1.EditAtom(key="atom0", inputs=["input0"])],
            sprite_sheets=[transcoder_v1.SpriteSheet(
                file_prefix="frame",
                sprite_width_pixels=1920, sprite_height_pixels=1080,
                column_count=1, row_count=1,
                interval=f"{interval_seconds}s", quality=100)],
            elementary_streams=[transcoder_v1.ElementaryStream(
                key="video_stream0",
                video_stream=transcoder_v1.VideoStream(
                    h264=transcoder_v1.VideoStream.H264CodecSettings(
                        bitrate_bps=500000, frame_rate=30,
                        height_pixels=360, width_pixels=640)))],
            mux_streams=[transcoder_v1.MuxStream(
                key="dummy", container="mp4",
                elementary_streams=["video_stream0"])])
        return self.submit_job("", output_uri_dir, config)

    def concat_clips(self, input_uris, output_uri, output_filename=None, clip_configs=None):
        """Concatenates multiple clips in order."""
        job_output_uri, key_name = self._prepare_output_config(output_uri, output_filename)
        inputs     = []
        edit_atoms = []

        if clip_configs:
            for i, cfg in enumerate(clip_configs):
                key = f"input{i}"
                inputs.append(transcoder_v1.Input(key=key, uri=cfg["uri"]))
                atom = transcoder_v1.EditAtom(key=f"atom{i}", inputs=[key])
                if cfg.get("duration"):
                    atom.end_time_offset = f"{cfg['duration']:.3f}s"
                edit_atoms.append(atom)
        else:
            uri_to_key    = {}
            input_counter = 0
            for i, uri in enumerate(input_uris):
                if uri not in uri_to_key:
                    key             = f"input{input_counter}"
                    uri_to_key[uri] = key
                    inputs.append(transcoder_v1.Input(key=key, uri=uri))
                    input_counter  += 1
                edit_atoms.append(
                    transcoder_v1.EditAtom(key=f"atom{i}", inputs=[uri_to_key[uri]]))

        config = transcoder_v1.JobConfig(
            inputs=inputs,
            edit_list=edit_atoms,
            elementary_streams=[
                transcoder_v1.ElementaryStream(
                    key="video_stream",
                    video_stream=transcoder_v1.VideoStream(
                        h264=transcoder_v1.VideoStream.H264CodecSettings(
                            bitrate_bps=5000000, frame_rate=30,
                            height_pixels=0, width_pixels=0))),
                transcoder_v1.ElementaryStream(
                    key="audio_stream",
                    audio_stream=transcoder_v1.AudioStream(codec="aac", bitrate_bps=64000))],
            mux_streams=[transcoder_v1.MuxStream(
                key=key_name, container="mp4",
                elementary_streams=["video_stream", "audio_stream"])])
        return self.submit_job("", job_output_uri, config)
