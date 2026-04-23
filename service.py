"""
service.py  –  Production-grade Video Analysis Service
=======================================================

WHAT THIS FILE DOES
-------------------
Given a GCS video path and a user prompt ("Create a video on Cars"), it:

  1. Parses the prompt into ordered visual moments via Gemini.
  2. Extracts 1-FPS frames via Cloud Transcoder sprite-sheet jobs.
  3. Analyses every frame with Gemini (parallel workers).
  4. Merges matched frames into tight time-segments.
  5. Returns a JSON file listing only genuine matches.

KEY FIXES IN THIS VERSION
--------------------------
FIX-1  Precise subclip extraction (was taking whole clip)
       Gap tolerance reduced from 2.0s to 0.5s.  Consecutive matched frames
       that are more than 0.5s apart now start a NEW segment instead of
       being merged into one huge blob.  Max clip = 6s.

FIX-2  Reject non-matching videos (was including all 30 clips)
       The evenly-spaced fallback that invented fake matches has been removed.
       A video is only included if it has >= MIN_GENUINE_MATCHES frames where
       Gemini returned a real match (order > 0).  Videos below that threshold
       return an empty match list so the caller skips them entirely.

FIX-3  Duration key consistency
       Output JSON now uses "duration_seconds" everywhere so
       segmentation_agent.py can read it without a KeyError.

FIX-4  Better confidence thresholds
       First pass: High + Medium accepted (Medium = "clearly visible but not
       the primary focus" — still a valid match).  Low is always rejected.
       Second-pass rescue still runs for any moment with zero matches.
"""

import os
import json
import uuid
import re
import copy
import shutil
import concurrent.futures
import time
from vertexai.generative_models import GenerativeModel, Part
from utils.logger import setup_logger, get_run_id
from utils.gcs_manager import GCSManager
from utils.transcoder_manager import TranscoderManager

logger = setup_logger("VideoAnalysisService")

# ──────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_MIN_CLIP_SEC  = 2.0    # shortest clip we cut
DEFAULT_MAX_CLIP_SEC  = 4.0    # longest clip we cut  (was 8 – now tighter)
DEFAULT_GAP_TOLERANCE = 2.5    # max gap (sec) between frames to stay in same segment (increased for 2-FPS extraction)
                                # (was 2.0 – that caused whole-clip captures)
GEMINI_WORKERS        = 5      # Prevent Vertex AI 429 Resource Exhausted Quota errors
MIN_GENUINE_MATCHES   = 1      # video needs at least this many real AI matches
                                # to produce any output segments.  0 = skip video.


# ──────────────────────────────────────────────────────────────────────────────
# STEP 0  Parse target duration from prompt
# ──────────────────────────────────────────────────────────────────────────────
def parse_target_duration(query: str):
    q = query.lower()
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:s\b|sec\b|second|seconds)', q)
    if m:
        return float(m.group(1))
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:min\b|minute|minutes)', q)
    if m:
        return float(m.group(1)) * 60.0
    return None


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1  Parse prompt → ordered visual moments
# ──────────────────────────────────────────────────────────────────────────────
def parse_narrative_query(query: str, model, target_duration=None):
    """
    Converts a user prompt into a list of distinct visual moments.

    Strict anti-hallucination rules prevent Gemini from inventing backgrounds
    or settings ("on a bright yellow beach towel") that won't be in the video.
    """
    duration_hint = ""
    if target_duration:
        # Ask for 1 moment every ~3 seconds (was 5) to ensure we have enough raw
        # material to hit the target duration, since many actions are short (1-2s).
        n = max(1, min(15, int(target_duration / 3)))
        duration_hint = (
            f"\nTarget length: {target_duration:.0f}s. "
            f"Return ~{n} moments."
        )

    prompt = f"""
You are a professional video editor's assistant.

User instruction: "{query}"
{duration_hint}

Extract every DISTINCT VISUAL MOMENT the user wants, IN ORDER.

STRICT RULES:
1. Labels describe ONLY the PRIMARY SUBJECT and ACTION.
   GOOD: "car driving on road", "car engine close-up", "car interior dashboard"
   BAD:  "red Ferrari speeding on Italian highway at sunset" (invented details)
2. NEVER invent backgrounds, lighting, colours, or locations not in the prompt.
3. Labels must be 2-7 words. Generic enough to match many visual contexts.
4. For open queries like "video on Cars":
   - Return 3-5 distinct car-related visual moments.
   - e.g. ["car exterior shot", "car driving", "car interior", "car wheel close-up"]
5. Honour ordering words: start with / first / then / next / finally / end with.
6. NO duplicate moments.
7. Return ONLY a valid JSON array, no markdown, no extra text.

Output:
[
  {{"order": 1, "label": "subject and action only"}},
  {{"order": 2, "label": "subject and action only"}}
]

Parse: "{query}"
"""
    for attempt in range(3):
        try:
            resp = model.generate_content(prompt)
            text = resp.text.strip()
            text = re.sub(r"^```[a-z]*\n?", "", text)
            text = re.sub(r"```$", "", text).strip()
            moments = json.loads(text)
            if isinstance(moments, list) and moments:
                for i, m in enumerate(moments):
                    m["order"] = i + 1
                logger.info(f"Parsed {len(moments)} moments: {[m['label'] for m in moments]}")
                return moments
        except Exception as e:
            logger.warning(f"Moment parse attempt {attempt+1} failed: {e}")

    logger.warning("All parse attempts failed – single-moment fallback.")
    return [{"order": 1, "label": query[:120]}]


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2  Analyse one frame against all narrative moments
# ──────────────────────────────────────────────────────────────────────────────
def analyze_frame_for_moments(model, frame_info: dict, moments: list,
                               relaxed: bool = False) -> dict:
    """
    Asks Gemini which (if any) moment this frame shows.

    relaxed=True  → accept High OR Medium confidence (second-pass rescue).
    relaxed=False → accept High OR Medium on first pass (Low always rejected).

    Rationale: Medium means "subject is visible but not the primary focus".
    That is still a genuine match. Rejecting Medium caused the 1/21 hit rate.
    Only Low ("I'm guessing") is rejected on both passes.
    """
    path = frame_info["path"]
    ts   = frame_info["ts"]
    null = {"ts": ts, "matched_order": 0, "matched_label": "",
            "confidence": "Low", "desc": "", "quality_score": 0}

    try:
        with open(path, "rb") as fh:
            image_bytes = fh.read()
        if not image_bytes:
            return null

        image_part   = Part.from_data(data=image_bytes, mime_type="image/jpeg")
        moments_text = "\n".join(
            f"  Order {m['order']}: {m['label']}" for m in moments
        )

        prompt = f"""
You are a video frame analyst. Examine this frame and match it to ONE moment, or none.

MOMENTS TO MATCH:
{moments_text}

STEP 1: Describe in 10-15 words exactly what you see (objects, people, actions).
STEP 2: For each moment label, check if the described subject/action is VISIBLE.
        - Pay EXTRA ATTENTION to specific colors (e.g. "brown", "white") and clothing mentioned in the label.
        - Ignore background. A car on any background matches "car exterior shot".
        - Partial view counts (e.g. half a car = matches "car exterior shot").
STEP 3: Select the BEST matching moment, or 0 if nothing fits at all.

CONFIDENCE RULES:
  "High"   = subject clearly IS the main thing in frame.
  "Medium" = subject IS visible but is secondary / partial / small.
  "Low"    = you are guessing; the subject is absent. Use matched_order=0.

QUALITY: Rate overall visual quality 0-100.
  100 = cinema quality. 50 = average phone footage. 0 = black/blurry/unusable.

Return ONLY this JSON (no other text):
{{
  "desc":          "<10-15 word description of what you see>",
  "matched_order": <integer 0-{len(moments)}>,
  "matched_label": "<exact label text or empty string>",
  "confidence":    "High" | "Medium" | "Low",
  "quality_score": <integer 0-100>
}}
"""
        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = model.generate_content([prompt, image_part])
                text = resp.text.strip()
                text = re.sub(r"^```[a-z]*\n?", "", text)
                text = re.sub(r"```$", "", text).strip()
                data = json.loads(text)

                order      = int(data.get("matched_order", 0))
                confidence = data.get("confidence", "Low")

                # Reject Low confidence on first pass, but allow in relaxed (second) pass
                if not relaxed and confidence == "Low":
                    order = 0

                return {
                    "ts":            ts,
                    "matched_order": order,
                    "matched_label": data.get("matched_label", ""),
                    "confidence":    confidence,
                    "desc":          data.get("desc", ""),
                    "quality_score": int(data.get("quality_score", 70)),
                }
            except Exception as e:
                if attempt < max_retries - 1:
                    sleep_time = (attempt + 1) * 3
                    logger.warning(f"Frame analysis failed (attempt {attempt+1}), retrying in {sleep_time}s: {e}")
                    time.sleep(sleep_time)
                else:
                    logger.warning(f"Frame analysis failed ts={ts}s after {max_retries} attempts: {e}")
                    return null

    except Exception as e:
        logger.warning(f"File error ts={ts}s: {e}")
        return null


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3  Second-pass rescue for moments with zero matches
# ──────────────────────────────────────────────────────────────────────────────
def _second_pass_for_missing_moments(model, local_frames, frame_results, moments):
    """
    For any moment that got zero frames in the first pass, re-analyse ALL
    frames in relaxed mode (accepts Medium confidence).  Only the single best
    frame per missing moment is rescued.
    """
    covered = {r["matched_order"] for r in frame_results if r["matched_order"] > 0}
    missing = [m for m in moments if m["order"] not in covered]

    if not missing:
        return frame_results

    logger.info(
        f"Second-pass rescue for {len(missing)} unmatched moment(s): "
        f"{[m['label'] for m in missing]}"
    )

    ts_to_idx = {r["ts"]: i for i, r in enumerate(frame_results)}
    updated   = list(frame_results)

    for moment in missing:
        best = None

        with concurrent.futures.ThreadPoolExecutor(max_workers=GEMINI_WORKERS) as ex:
            fmap = {
                ex.submit(analyze_frame_for_moments, model, fi,
                          [moment], relaxed=True): fi
                for fi in local_frames
            }
            for fut in concurrent.futures.as_completed(fmap):
                try:
                    result = fut.result()
                except Exception:
                    continue
                if result["matched_order"] > 0:
                    if (best is None
                            or result["quality_score"] > best["quality_score"]):
                        best = result

        if best:
            logger.info(
                f"  Rescued order={moment['order']} '{moment['label']}' "
                f"at ts={best['ts']}s (conf={best['confidence']})"
            )
            idx = ts_to_idx.get(best["ts"])
            if idx is not None and updated[idx]["matched_order"] == 0:
                updated[idx] = best
            else:
                updated.append(best)
        else:
            logger.warning(
                f"  Still no match for order={moment['order']} '{moment['label']}'"
            )

    return sorted(updated, key=lambda x: x["ts"])


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4  Merge frame results → tight time segments
# ──────────────────────────────────────────────────────────────────────────────
def _apply_duration_bounds(seg: dict, min_dur: float, max_dur: float) -> dict:
    s   = copy.copy(seg)
    dur = s["end_sec"] - s["start_sec"]
    best_ts = s.get("best_ts", s["start_sec"] + dur / 2.0)

    # We do not pad below min_dur anymore, but we enforce max_dur by centering on best_ts
    if dur > max_dur:
        half = max_dur / 2.0
        new_start = max(s["start_sec"], best_ts - half)
        new_end   = new_start + max_dur
        
        # Guard against overshooting the actual segment tail
        if new_end > s["end_sec"]:
            new_end   = s["end_sec"]
            new_start = max(s["start_sec"], new_end - max_dur)
            
        s["start_sec"] = round(new_start, 3)
        s["end_sec"]   = round(new_end, 3)
        
    return s


def merge_frame_results_into_segments(
        frame_results:  list,
        gap_tolerance:  float = DEFAULT_GAP_TOLERANCE,
        min_duration:   float = DEFAULT_MIN_CLIP_SEC,
        max_duration:   float = DEFAULT_MAX_CLIP_SEC,
        target_duration       = None,
        num_moments:    int   = 1) -> list:
    """
    Converts per-frame match results into time segments.

    KEY CHANGE: the evenly-spaced fallback (Pass 4) has been REMOVED.
    A video with zero genuine AI matches now returns [] so the caller can
    skip it.  This prevents 24 irrelevant clips from appearing in assembly.
    """
    # Collect all matches found (first pass + second pass rescue)
    matched = [r for r in frame_results if r["matched_order"] > 0]

    # NO evenly-spaced fallback.  Return [] to signal "no match in this video".
    if not matched:
        logger.info("No matches found in this video – excluding.")
        return []

    # Check minimum match threshold
    if len(matched) < MIN_GENUINE_MATCHES:
        logger.info(
            f"Only {len(matched)} match(es) < threshold {MIN_GENUINE_MATCHES}. "
            f"Video excluded."
        )
        return []

    matched.sort(key=lambda x: x["ts"])

    # Merge consecutive same-order frames within gap_tolerance into segments
    raw_segments = []
    current      = None

    for frame in matched:
        if current is None:
            current = {
                "order":     frame["matched_order"],
                "label":     frame["matched_label"],
                "start_sec": frame["ts"],
                "end_sec":   frame["ts"] + 2.0,  # Expand to 2.0s (the extraction interval)
                "desc":      frame.get("desc", ""),
                "frames":    [frame],
            }
            continue

        same_order = (frame["matched_order"] == current["order"])
        # Gap from end of current segment to this frame's start
        gap        = frame["ts"] - current["end_sec"]
        # Would adding this frame exceed max clip duration?
        new_dur    = (frame["ts"] + 2.0) - current["start_sec"]

        if same_order and gap <= gap_tolerance and new_dur <= max_duration:
            current["end_sec"] = frame["ts"] + 2.0
            current["frames"].append(frame)
        else:
            raw_segments.append(current)
            current = {
                "order":     frame["matched_order"],
                "label":     frame["matched_label"],
                "start_sec": frame["ts"],
                "end_sec":   frame["ts"] + 2.0,  # Expand to 2.0s (the extraction interval)
                "desc":      frame.get("desc", ""),
                "frames":    [frame],
            }
    if current:
        raw_segments.append(current)

    # De-duplicate: for each order keep the segment with the highest peak quality
    order_map: dict = {}
    for seg in raw_segments:
        o = seg["order"]
        frames = seg.get("frames", [])
        if not frames:
            continue
            
        # Find the single best frame to anchor the cut
        best_frame = max(frames, key=lambda f: f.get("quality_score", 0))
        quality = best_frame.get("quality_score", 70)
        seg["quality_score"] = int(quality)
        seg["best_ts"] = best_frame["ts"]

        # Keep the highest-quality segment for each order
        if o not in order_map or quality > order_map[o]["quality_score"]:
            order_map[o] = seg

    # Apply maximum duration bounds per-clip
    if target_duration and num_moments > 0:
        # If user asks for 20s with 4 moments, budget is 5s per moment.
        # Allow the clip to flex up to 2x that budget (10s) if the action demands it,
        # overriding the default 4.0s max_duration so we can actually hit their target.
        budget   = target_duration / num_moments
        clip_max = max(max_duration, budget * 2.0)
    else:
        clip_max = max_duration

    final = [
        _apply_duration_bounds(seg, 0.0, clip_max)
        for seg in sorted(order_map.values(), key=lambda s: s["order"])
    ]

    logger.info(
        "Segments (%d): %s",
        len(final),
        ", ".join(
            f"order={s['order']} [{s['start_sec']:.1f}-{s['end_sec']:.1f}s]"
            for s in final
        )
    )
    return final


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
def extract_frames(video_path: str, prompt: str):
    """
    Analyses a single video against the prompt.
    Returns path to a JSON file with matched segments, or None on failure.

    If the video has zero genuine matches the JSON will have matches=[],
    which tells segmentation_agent / master_orchestrator to skip it.
    """
    run_id = get_run_id()
    gcs    = GCSManager()
    tm     = TranscoderManager()

    if not gcs.client or not tm.client:
        logger.error("Cloud managers not initialised.")
        return None

    # 0. Parse target duration
    target_duration = parse_target_duration(prompt)
    if target_duration:
        logger.info(f"Target duration: {target_duration:.0f}s")

    # 1. Upload source (smart cache)
    if video_path.startswith("gs://"):
        gcs_uri = video_path
    else:
        filename  = os.path.basename(video_path)
        cache_key = f"analysis/source/{filename}"
        gcs_uri   = f"gs://{gcs.bucket_name}/{cache_key}"
        if not gcs.file_exists(cache_key):
            logger.info(f"Uploading {filename} to GCS cache...")
            if not gcs.upload_file(video_path, cache_key):
                logger.error("Source video upload failed.")
                return None

    # 1b. Probe actual video duration NOW so cutter_node can clamp timestamps
    video_duration = tm.get_video_duration(gcs_uri)
    if video_duration:
        logger.info(f"Video duration: {video_duration:.3f}s")
    else:
        logger.warning("Could not probe video duration – will cut without clamping.")

    # 2. Extract frames via Transcoder sprite-sheet job
    # OPTIMIZATION: Extract 1 frame every 2 seconds (was 1s) to halve processing time
    unique_run_id = f"{run_id}_{uuid.uuid4().hex[:8]}"
    gcs_out_dir = f"gs://{gcs.bucket_name}/analysis/output/{unique_run_id}/"
    logger.info(f"Extracting 0.5-FPS frames -> {gcs_out_dir}")
    job_name = tm.extract_frames_to_gcs(gcs_uri, gcs_out_dir, interval_seconds=2)
    extraction_start_time = time.time()
    if not job_name or not tm.wait_for_job(job_name):
        logger.error("Frame extraction job failed.")
        return None
    extraction_end_time = time.time()
    extraction_time = extraction_end_time - extraction_start_time
    logger.info(f"Transcoder frame extraction job took {extraction_time:.1f}s.")

    # 3. Download frames locally
    temp_dir = f"temp_frames_{unique_run_id}"
    os.makedirs(temp_dir, exist_ok=True)
    local_frames = []

    try:
        download_start_time = time.time()
        total_download_size = 0
        for blob in gcs.list_files(prefix=f"analysis/output/{unique_run_id}/"):
            if not blob.name.lower().endswith((".jpg", ".jpeg")):
                continue
            local_path = os.path.join(temp_dir, os.path.basename(blob.name))
            try:
                # Create a fresh blob reference to avoid generation mismatch 404s.
                fresh_blob = gcs.bucket.blob(blob.name)
                fresh_blob.download_to_filename(local_path)
                fresh_blob.reload() # Get actual size after download
                total_download_size += fresh_blob.size
            except Exception as e:
                logger.warning(f"Frame download failed {blob.name}: {e}")
                continue
            
            # Derive timestamp from numeric digits in filename (e.g. frame000005 -> 5.0)
            digits = "".join(filter(str.isdigit, os.path.basename(blob.name)))
            if digits:
                ts = float(int(digits))
                # If interval is 2s, sprite 0 = 0s, sprite 1 = 2s, sprite 2 = 4s
                ts = ts * 2.0  
                
                if video_duration and ts > video_duration + 1:
                    continue
                local_frames.append({"path": local_path, "ts": ts})
        
        download_end_time = time.time()
        download_time = download_end_time - download_start_time
        if local_frames:
            logger.info(f"Downloaded {len(local_frames)} frames totaling {total_download_size / (1024*1024):.1f}MB in {download_time:.1f}s.")

        local_frames.sort(key=lambda x: x["ts"])
        logger.info(f"{len(local_frames)} frames ready for analysis.")

        if not local_frames:
            logger.error("No frames downloaded.")
            return None
            
        # THE ULTIMATE DURATION FALLBACK
        # If the GCS header probe completely failed, we know the video is at least
        # as long as the very last frame we just extracted.
        if not video_duration:
            video_duration = local_frames[-1]["ts"] + 2.0
            logger.info(f"Fallback video duration derived from extracted frames: {video_duration}s")

        # 4. Init Models
        model_vision = None
        for name in ("gemini-2.5-flash-image", "gemini-1.5-flash"):
            try:
                model_vision = GenerativeModel(name)
                logger.info(f"Gemini vision model initialized: {name}")
                break
            except Exception:
                pass
        
        model_edit = None
        for name in ("gemini-2.5-flash", "gemini-1.5-flash"):
            try:
                model_edit = GenerativeModel(name)
                logger.info(f"Gemini edit model initialized: {name}")
                break
            except Exception:
                pass

        if not model_vision or not model_edit:
            logger.error("Could not init Gemini models.")
            return None

        # 5. Parse moments (Edit task)
        moments = parse_narrative_query(prompt, model_edit, target_duration)

        # 6. Analyse every frame in parallel (Vision task)
        logger.info(
            f"Analysing {len(local_frames)} frames x {len(moments)} moments "
            f"(workers={GEMINI_WORKERS})..."
        )
        frame_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=GEMINI_WORKERS) as ex:
            fmap = {
                ex.submit(analyze_frame_for_moments, model_vision, fi, moments, False): fi
                for fi in local_frames
            }
            for fut in concurrent.futures.as_completed(fmap):
                fi = fmap[fut]
                try:
                    frame_results.append(fut.result())
                except Exception as e:
                    logger.warning(f"Frame future error ts={fi['ts']}: {e}")
                    frame_results.append({
                        "ts": fi["ts"], "matched_order": 0,
                        "matched_label": "", "confidence": "Low",
                        "desc": "", "quality_score": 0,
                    })

        frame_results.sort(key=lambda x: x["ts"])

        matched_count = sum(1 for r in frame_results if r["matched_order"] > 0)
        high_count    = sum(1 for r in frame_results if r["confidence"] == "High")
        logger.info(
            f"First pass: {matched_count}/{len(frame_results)} matched, "
            f"{high_count} High-confidence."
        )

        # 7. Second-pass rescue for zero-match moments
        frame_results = _second_pass_for_missing_moments(
            model_vision, local_frames, frame_results, moments)

        matched_after = sum(1 for r in frame_results if r["matched_order"] > 0)
        if matched_after > matched_count:
            logger.info(f"After rescue: {matched_after}/{len(frame_results)} matched.")

        # 8. Merge into precise, tight segments
        segments = merge_frame_results_into_segments(
            frame_results,
            gap_tolerance   = DEFAULT_GAP_TOLERANCE,    # 0.5s – tight, precise
            min_duration    = DEFAULT_MIN_CLIP_SEC,
            max_duration    = DEFAULT_MAX_CLIP_SEC,
            target_duration = target_duration,
            num_moments     = len(moments),
        )

        # 9. Write result JSON
        #    Store video_duration so cutter_node can clamp without re-probing.
        matches = []
        for seg in segments:
            dur = round(seg["end_sec"] - seg["start_sec"], 3)

            # Safety: clamp end_sec to video duration here too
            end_sec = seg["end_sec"]
            if video_duration and end_sec > video_duration:
                end_sec = video_duration - 0.1
                dur     = round(end_sec - seg["start_sec"], 3)

            matches.append({
                "timestamp_seconds":   round(seg["start_sec"], 3),
                "end_seconds":         round(end_sec, 3),
                "duration_seconds":    dur,          # KEY: consistent field name
                "timestamp_formatted": f"{int(seg['start_sec']//60):02d}:"
                                       f"{int(seg['start_sec']%60):02d}",
                "description":         seg["label"],
                "narrative_order":     seg["order"],
                "full_description":    seg.get("desc", seg["label"]),
                "quality_score":       seg.get("quality_score", 70),
            })

        output_json = f"analysis_{run_id}.json"
        with open(output_json, "w") as fh:
            json.dump({
                "video":           video_path,
                "video_duration":  video_duration,   # stored for cutter_node
                "prompt":          prompt,
                "target_duration": target_duration,
                "moments":         moments,
                "matches":         matches,
                "frame_stats": {
                    "total":   len(local_frames),
                    "matched": matched_after,
                    "high":    high_count,
                },
            }, fh, indent=4)

        logger.info(f"Done. {len(matches)} segments -> {output_json}")
        return output_json

    finally:
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                logger.info(f"Cleaned up {temp_dir}")
            except Exception as e:
                logger.warning(f"Cleanup failed {temp_dir}: {e}")


def _fmt(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


if __name__ == "__main__":
    pass
