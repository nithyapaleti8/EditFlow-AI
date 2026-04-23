import os
import json
import uuid
import shutil
import glob
from typing import TypedDict, List, Dict, Literal
from langgraph.graph import StateGraph, END
from utils.logger import setup_logger
from utils.gcs_manager import GCSManager

logger = setup_logger("MasterOrchestrator")

from service import extract_frames
from video_agents.frame_ranking_agent import process_video as run_ranking
from video_agents.segmentation_agent import run_segmentation_agent
from video_agents.prompt_matching_agent import run_prompt_matching
from video_agents.assembly_agent import run_assembly_agent
from video_agents.transformation_agent import run_transformation_agent
from video_agents.image_to_video_agent import run_image_to_video_agent


class MasterState(TypedDict):
    user_query:    str
    target_videos: List[str]
    intent:        Literal["extract", "rank", "segment", "assemble", "transform", "slideshow"]
    results:       List[Dict]
    final_report:  str


# ─────────────────────────────────────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────────────────────────────────────

def prompt_matching_node(state: MasterState):
    logger.info("Analysing user intent…")
    result = run_prompt_matching(state["user_query"])
    videos = state.get("target_videos") or result["target_videos"]
    logger.info(f"Intent: {result['intent']} | {len(videos)} video(s)")
    return {"intent": result["intent"], "target_videos": videos}


def extraction_worker(state: MasterState):
    logger.info("Running Extraction Agent")
    import concurrent.futures

    def _extract(v):
        try:
            path = extract_frames(v, state["user_query"])
            return {"video": v, "report": path, "type": "json"}
        except Exception as e:
            logger.error(f"Extraction failed for {v}: {e}")
            return None

    reports = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_extract, state["target_videos"]):
            if res:
                reports.append(res)
    return {"results": reports}


def ranking_worker(state: MasterState):
    logger.info("Running Ranking Agent")
    reports = []
    for v in state["target_videos"]:
        frames = run_ranking(v, state["user_query"])
        reports.append({"video": v, "best_frames": frames, "type": "images"})
    return {"results": reports}


def segmentation_worker(state: MasterState):
    logger.info("Running Segmentation Agent (Parallel)")
    import concurrent.futures
    all_clips    = []
    all_metadata = []

    def _segment(v):
        try:
            return run_segmentation_agent(v, state["user_query"])
        except Exception as e:
            logger.error(f"Segmentation failed for {v}: {e}")
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for results_list in ex.map(_segment, state["target_videos"]):
            for item in (results_list or []):
                if isinstance(item, dict) and "path" in item:
                    all_clips.append(item["path"])
                    all_metadata.append(item)
                elif isinstance(item, str):
                    all_clips.append(item)
                    all_metadata.append({
                        "path":            item,
                        "description":     "segment",
                        "narrative_order": len(all_metadata) + 1,
                        "duration_seconds": 0,
                    })

    # Deduplicate by narrative_order: Keep ONLY the absolute best clip per moment 
    # across all uploaded videos. This prevents duplicate shots of the same action.
    grouped_meta = {}
    for meta in all_metadata:
        order = meta.get("narrative_order", 999)
        if order not in grouped_meta:
            grouped_meta[order] = []
        grouped_meta[order].append(meta)

    final_metadata = []
    for order, metas in grouped_meta.items():
        # Sort by quality, highest first
        metas.sort(key=lambda m: m.get("quality_score", 0), reverse=True)
        # Keep ONLY the single best clip for this moment
        final_metadata.append(metas[0])

    final_metadata.sort(key=lambda c: c.get("narrative_order", 999))
    
    all_clips = [c["path"] for c in final_metadata]
    total_dur = sum(c.get("duration_seconds", 0) for c in final_metadata)
    logger.info(f"Segmentation: {len(all_clips)} clips, ~{total_dur:.1f}s total")
    return {"results": [{"segmented_clips": all_clips, "clip_metadata": final_metadata}]}


def transformation_worker(state: MasterState):
    logger.info("Running Transformation Agent")
    clips = []
    for r in (state.get("results") or []):
        clips.extend(r.get("segmented_clips", []))
    targets = clips or state["target_videos"]
    if not targets:
        return {"results": [{"status": "Failed - No input"}]}
    results = []
    for v in targets:
        out = run_transformation_agent(v, state["user_query"])
        if out:
            results.append(out)
    return {"results": [{"transformed_clips": results}]}


def assembly_worker(state: MasterState):
    """
    Passes full clip_metadata (including narrative_order and duration_seconds)
    to run_assembly_agent for deterministic, correctly-ordered assembly.
    """
    logger.info("Running Assembly Agent")
    clips         = []
    clip_metadata = []

    # ── 1. Rich metadata from segmentation ────────────────────────────────
    for r in (state.get("results") or []):
        if r.get("clip_metadata"):
            for meta in r["clip_metadata"]:
                if meta.get("path"):
                    clips.append(meta["path"])
                    clip_metadata.append(meta)
        elif r.get("segmented_clips"):
            for i, path in enumerate(r["segmented_clips"]):
                clips.append(path)
                clip_metadata.append({
                    "path":            path,
                    "description":     "Action segment",
                    "narrative_order": i + 1,
                    "duration_seconds": 0,
                })

    # ── 2. Raw source video fallback (REMOVED) ─────────────────────────────
    # We no longer fall back to joining all original videos if the AI finds nothing.
    # If the user's prompt doesn't match the footage, we should tell them, not just 
    # dump their entire camera roll back at them.
    
    if not clips:
        logger.warning("No matching segments found for the provided prompt.")
        return {"results": [{"error": "No matching footage found for your prompt. Try a different description."}]}

    unique_filename = f"final_{uuid.uuid4().hex[:8]}.mp4"
    output_path, final_clips = run_assembly_agent(
        video_paths    = [],
        query          = state["user_query"],
        storyboard     = None,
        output_filename= unique_filename,
        clip_metadata  = clip_metadata,
    )

    if not output_path:
        return {"results": [{"error": "Assembly failed."}]}
    return {"results": [{"final_video": output_path, "segments": final_clips}]}


def slideshow_worker(state: MasterState):
    folder = ("best_frames"
              if os.path.exists("best_frames") and os.listdir("best_frames")
              else "extracted_frames")
    return {"results": [{"slideshow_video": run_image_to_video_agent(folder)}]}


def final_reporter(state: MasterState):
    logger.info("Generating Final Report")
    intent      = state["intent"]
    results     = []
    final_video = None

    for r in (state.get("results") or []):
        if "final_video" in r:
            final_video = r["final_video"]
            results.append(r)
            break

    summary = f"Intent '{intent}' complete."
    if intent == "assemble":
        summary += f" Output: '{final_video}'." if final_video else " WARNING: no output."

    logger.info(summary)

    # Cleanup (keep segmented_clips/ for the UI)
    for d in ["extracted_frames", "best_frames", "transformed_clips",
              "temp_downloads", "temp_uploads"]:
        if not os.path.exists(d):
            continue
        for fname in os.listdir(d):
            fp = os.path.join(d, fname)
            try:
                os.unlink(fp) if os.path.isfile(fp) else shutil.rmtree(fp)
            except Exception as e:
                logger.warning(f"Cleanup failed {fp}: {e}")

    for pattern in ("*_results.json", "analysis_*.json", "edited_*.json"):
        for f in glob.glob(pattern):
            try: os.remove(f)
            except Exception: pass

    return {"final_report": summary,
            "results": results or state.get("results", [])}


# ─────────────────────────────────────────────────────────────────────────────
# Routing
# ─────────────────────────────────────────────────────────────────────────────
def route_by_intent(state):
    return state["intent"]

def route_after_segment(state):
    return "assembly_node" if state["intent"] == "assemble" else "reporter"


# ─────────────────────────────────────────────────────────────────────────────
# Graph
# ─────────────────────────────────────────────────────────────────────────────
def create_master_orchestrator():
    wf = StateGraph(MasterState)
    wf.add_node("matcher",        prompt_matching_node)
    wf.add_node("extract_node",   extraction_worker)
    wf.add_node("rank_node",      ranking_worker)
    wf.add_node("segment_node",   segmentation_worker)
    wf.add_node("transform_node", transformation_worker)
    wf.add_node("slideshow_node", slideshow_worker)
    wf.add_node("assembly_node",  assembly_worker)
    wf.add_node("reporter",       final_reporter)

    wf.set_entry_point("matcher")
    wf.add_conditional_edges("matcher", route_by_intent, {
        "extract":   "extract_node",
        "rank":      "rank_node",
        "segment":   "segment_node",
        "transform": "transform_node",
        "slideshow": "slideshow_node",
        "assemble":  "segment_node",
    })
    wf.add_conditional_edges("segment_node", route_after_segment, {
        "assembly_node": "assembly_node",
        "reporter":      "reporter",
    })
    for node in ("extract_node", "rank_node", "transform_node",
                 "slideshow_node", "assembly_node"):
        wf.add_edge(node, "reporter")
    wf.add_edge("reporter", END)
    return wf.compile()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app   = create_master_orchestrator()
    query = input("\n--- AI Video Agent ---\nRequest: ").strip()
    if not query:
        print("Empty query. Exiting.")
        exit()

    res = app.invoke({
        "user_query":    query,
        "target_videos": [],
        "intent":        "extract",
        "results":       [],
        "final_report":  "",
    })

    final_video = None
    for r in (res.get("results") or []):
        if "final_video" in r:
            final_video = r["final_video"]
            break

    if final_video:
        print(f"\nFinal video: {final_video}")
        if final_video.startswith("gs://"):
            if input("Download? (y/n): ").strip().lower() == "y":
                local = os.path.basename(final_video)
                GCSManager().download_from_uri(final_video, local)
                print(f"Saved: {local}")
