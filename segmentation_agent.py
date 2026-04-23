import os
import json
import re
import uuid
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from service import extract_frames
from utils.logger import setup_logger, get_run_id
from utils.gcs_manager import GCSManager
from utils.transcoder_manager import TranscoderManager

logger = setup_logger("SegmentationAgent")

OUTPUT_DIR = "segmented_clips"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class SegmentationState(TypedDict):
    video_path:      str
    query:           str
    segments:        List[Dict]
    output_clips:    List[str]
    clip_metadata:   List[Dict]   # {path, description, narrative_order, duration_seconds}
    status:          str


# ─────────────────────────────────────────────────────────────────────────────
# Node 1 – Analyser
# ─────────────────────────────────────────────────────────────────────────────
def analyzer_node(state: SegmentationState):
    video_path = state["video_path"]
    query      = state["query"]
    logger.info(f"Analyser → '{os.path.basename(video_path)}' | '{query}'")

    try:
        json_path = extract_frames(video_path, query)
    except Exception as e:
        logger.error(f"Frame extraction failed: {e}")
        return {"segments": []}

    if not json_path or not os.path.exists(json_path):
        logger.warning("No results file from service.")
        return {"segments": []}

    with open(json_path, "r") as f:
        data = json.load(f)

    matches = data.get("matches", [])
    if not matches:
        logger.info("No matching segments found.")
        return {"segments": []}

    # service.py already:
    #   - merged frames, de-duplicated per order, applied duration budget
    # We just pass through with safety clamps (2s min, 30s max).
    final_segments = []
    for m in matches:
        start = float(m["timestamp_seconds"])
        end   = float(m.get("end_seconds", start + 3.0))
        dur   = end - start

        if dur > 30.0:
            end = start + 30.0

        final_segments.append({
            "start_sec":            round(start, 3),
            "end_sec":              round(end,   3),
            "duration_sec":         round(end - start, 3),
            "semantic_description": m.get("description", "matched segment"),
            "narrative_order":      int(m.get("narrative_order", 999)),
            "quality_score":        int(m.get("quality_score", 70)),
        })

    final_segments.sort(key=lambda s: s["narrative_order"])
    logger.info(f"{len(final_segments)} segments | orders: "
                f"{[s['narrative_order'] for s in final_segments]}")
    return {"segments": final_segments}


# ─────────────────────────────────────────────────────────────────────────────
# Node 2 – Cutter
# ─────────────────────────────────────────────────────────────────────────────
def cutter_node(state: SegmentationState):
    segments   = state["segments"]
    video_path = state["video_path"]

    if not segments:
        return {"output_clips": [], "clip_metadata": []}

    gcs = GCSManager()
    tm  = TranscoderManager()

    # Smart-cache: upload source video once
    input_uri = video_path
    if not input_uri.startswith("gs://"):
        blob_name = f"source_cache/{os.path.basename(video_path)}"
        if gcs.file_exists(blob_name):
            input_uri = f"gs://{gcs.bucket_name}/{blob_name}"
            logger.info(f"Cache hit: {blob_name}")
        else:
            logger.info("Uploading source to GCS…")
            input_uri = gcs.upload_file(video_path, blob_name)
        if not input_uri:
            logger.error("Source upload failed.")
            return {"output_clips": [], "clip_metadata": []}

    run_id         = get_run_id()
    submitted_jobs = []    # (job_name, output_uri, segment)

    for seg in segments:
        start = seg["start_sec"]
        end   = seg["end_sec"]
        order = seg["narrative_order"]
        desc  = seg["semantic_description"]

        safe_tag   = re.sub(r"[^a-zA-Z0-9_]", "_", desc)[:40].strip("_") or "moment"
        # Include run_id and random uuid to prevent collisions
        unique_suffix = uuid.uuid4().hex[:4]
        filename   = f"order{order:03d}_{run_id[-4:]}_{unique_suffix}_{safe_tag}.mp4"
        blob_name  = f"runs/{run_id}/clips/{filename}"
        output_uri = f"gs://{gcs.bucket_name}/{blob_name}"

        logger.info(f"Cut job: order={order} [{start:.3f}s → {end:.3f}s] "
                    f"({end-start:.1f}s) '{desc}'")
        job = tm.cut_segment(input_uri, output_uri, f"{start:.3f}s", f"{end:.3f}s")
        if job:
            submitted_jobs.append((job, output_uri, seg))
        else:
            logger.error(f"Failed to submit cut for order={order}")

    logger.info(f"Waiting for {len(submitted_jobs)} Transcoder jobs…")
    clip_metadata = []

    for job_name, out_uri, seg in submitted_jobs:
        success, error_msg = tm.wait_for_job(job_name)
        if success:
            clip_metadata.append({
                "path":             out_uri,
                "description":      seg["semantic_description"],
                "narrative_order":  seg["narrative_order"],
                "duration_seconds": seg["duration_sec"],
                "quality_scores": {
                    "blur": seg.get("blur_score", 0),
                    "brightness": seg.get("brightness_score", 0),
                    "confidence": seg.get("confidence", 0),
                },
                "quality_score": seg.get("quality_score", 70) # Pass aggregated score
            })
            logger.info(f"Clip ready order={seg['narrative_order']}: "
                        f"{seg['duration_sec']:.1f}s → {out_uri}")
        else:
            logger.error(f"Transcoder failed for order={seg['narrative_order']}")

    clip_metadata.sort(key=lambda c: c["narrative_order"])
    return {"output_clips": [c["path"] for c in clip_metadata],
            "clip_metadata": clip_metadata}


def reporter_node(state: SegmentationState):
    clips = state.get("output_clips", [])
    meta  = state.get("clip_metadata", [])
    total = sum(c.get("duration_seconds", 0) for c in meta)
    logger.info(f"Segmentation done: {len(clips)} clips, ~{total:.1f}s total.")
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Graph
# ─────────────────────────────────────────────────────────────────────────────
def create_segmenter():
    wf = StateGraph(SegmentationState)
    wf.add_node("analyzer", analyzer_node)
    wf.add_node("cutter",   cutter_node)
    wf.add_node("reporter", reporter_node)
    wf.set_entry_point("analyzer")
    wf.add_edge("analyzer", "cutter")
    wf.add_edge("cutter",   "reporter")
    wf.add_edge("reporter", END)
    return wf.compile()


def run_segmentation_agent(video_path: str, query: str) -> list:
    """
    Returns clip metadata sorted by narrative_order:
        [{"path": str, "description": str,
          "narrative_order": int, "duration_seconds": float}, ...]
    """
    logger.info(f"Segmentation Agent | video={video_path}")
    agent  = create_segmenter()
    result = agent.invoke({
        "video_path":    video_path,
        "query":         query,
        "segments":      [],
        "output_clips":  [],
        "clip_metadata": [],
        "status":        "running",
    })
    meta = result.get("clip_metadata", [])
    meta.sort(key=lambda c: c.get("narrative_order", 999))
    return meta


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video",  required=True)
    p.add_argument("--query",  required=True)
    args = p.parse_args()
    for r in run_segmentation_agent(args.video, args.query):
        print(r)
