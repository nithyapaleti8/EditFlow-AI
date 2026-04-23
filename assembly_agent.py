import os
import json
import time
import vertexai
from vertexai.preview.generative_models import GenerativeModel
from google.oauth2 import service_account
from utils.gcs_manager import GCSManager
from utils.transcoder_manager import TranscoderManager
from utils.logger import get_run_id


def _get_gemini_model():
    try:
        project_id, creds = None, None
        if os.path.exists("service_account.json"):
            with open("service_account.json", "r") as f:
                info = json.load(f)
            project_id = info["project_id"]
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/cloud-platform"])
        vertexai.init(project=project_id, location="us-central1", credentials=creds)
        model_names = ("gemini-2.5-flash", "gemini-1.5-flash")
        for name in model_names:
            try:
                return GenerativeModel(name)
            except Exception:
                pass
    except Exception as e:
        print(f"[Assembly] Auth error: {e}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Primary: deterministic sort by narrative_order  (no AI call)
# ─────────────────────────────────────────────────────────────────────────────
def _sequence_by_narrative_order(clip_metadata: list) -> list:
    """
    Sort clips by narrative_order set during segmentation.
    Deduplicates: selects the BEST single clip for each unique narrative_order.
    """
    # Group by order
    grouped = {}
    for c in clip_metadata:
        order = c.get("narrative_order", 999)
        if order not in grouped:
            grouped[order] = []
        grouped[order].append(c)
    
    # Select best clip for each order (highest quality score, then longest duration)
    selected = []
    for order in sorted(grouped.keys()):
        candidates = grouped[order]
        # Sort desc by quality, then desc by duration
        candidates.sort(key=lambda x: (x.get("quality_score", 0), x.get("duration_seconds", 0)), reverse=True)
        best = candidates[0]
        selected.append(best)
        print(f"  [Assembly] Order {order}: Selected '{best.get('description')}' "
              f"(Qual: {best.get('quality_score')}, Dur: {best.get('duration_seconds')}s)")

    print(f"[Assembly] Deterministic sequence: {[s.get('narrative_order') for s in selected]}")
    
    return [{
        "path":            c["path"],
        "description":     c.get("description", ""),
        "narrative_order": c.get("narrative_order", 999),
        "duration":        c.get("duration_seconds", 0),
        "transition":      "black",
    } for c in selected]


# ─────────────────────────────────────────────────────────────────────────────
# Fallback: ask Gemini to order clips (only when no narrative_order present)
# ─────────────────────────────────────────────────────────────────────────────
def _sequence_with_gemini(clip_metadata: list, query: str) -> list:
    print(f"[Assembly] Gemini fallback sequencing {len(clip_metadata)} clips…")
    default = [{
        "path": c["path"], "description": c.get("description", ""),
        "narrative_order": i + 1, "transition": "black",
    } for i, c in enumerate(clip_metadata)]

    if not query:
        return default
    model = _get_gemini_model()
    if not model:
        return default

    ctx = [{"filename": os.path.basename(c["path"]),
            "content":  c.get("description", "No description")}
           for c in clip_metadata]

    prompt = f"""
You are an expert AI Film Editor. Follow the Director's instructions EXACTLY.

USER INSTRUCTION: "{query}"

AVAILABLE CLIPS (unordered):
{json.dumps(ctx, indent=2)}

Re-order clips to match the user's narrative intent. Honour explicit ordering words.

OUTPUT — JSON ONLY:
{{
  "sequence": [
    {{ "clip": "exact_filename.mp4", "transition_after": "black" }},
    ...
  ]
}}
"""
    try:
        resp = model.generate_content(prompt)
        text = resp.text.strip()
        if text.startswith("```json"): text = text[7:-3]
        elif text.startswith("```"):   text = text[3:-3]
        seq      = json.loads(text).get("sequence", [])
        name_map = {os.path.basename(c["path"]): c for c in clip_metadata}
        plan, used = [], set()
        for idx, item in enumerate(seq):
            fn = item.get("clip")
            if fn in name_map:
                c = name_map[fn]
                plan.append({"path": c["path"], "description": c.get("description", ""),
                              "narrative_order": idx + 1,
                              "transition": item.get("transition_after", "black")})
                used.add(fn)
        for c in clip_metadata:
            if os.path.basename(c["path"]) not in used:
                plan.append({"path": c["path"], "description": c.get("description", ""),
                              "narrative_order": len(plan) + 1, "transition": "black"})
        return plan
    except Exception as e:
        print(f"[Assembly] Gemini sequencing failed ({e}). Using input order.")
        return default


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────
def run_assembly_agent(
        video_paths:     list = None,
        query:           str  = None,
        storyboard:      list = None,
        output_filename: str  = None,
        clip_metadata:   list = None,
) -> tuple[str | None, list]:
    """
    Assembles clips in the user's intended narrative order.

    Preferred: pass clip_metadata with narrative_order → fully deterministic.
    Fallback:  pass video_paths (+ optional storyboard) → Gemini-ordered.
    """
    if not video_paths and not clip_metadata:
        print("[Assembly] No clips provided.")
        return None, []

    gcs    = GCSManager()
    tm     = TranscoderManager()
    run_id = get_run_id()

    if not output_filename:
        output_filename = f"final_output_{int(time.time())}.mp4"

    # ── Sequence decision ──────────────────────────────────────────────────
    if clip_metadata:
        has_order = any("narrative_order" in c for c in clip_metadata)
        plan = (_sequence_by_narrative_order(clip_metadata) if has_order
                else _sequence_with_gemini(clip_metadata, query))
    else:
        legacy = [{"path": p,
                   "description": storyboard[i] if storyboard and i < len(storyboard)
                                  else "Video segment"}
                  for i, p in enumerate(video_paths or [])]
        plan = _sequence_with_gemini(legacy, query)

    print(f"\n[Assembly] Assembling {len(plan)} clips…")

    # ── Upload local clips to GCS (smart cache) ────────────────────────────
    valid_plan = []
    for item in plan:
        v   = item["path"]
        uri = None
        if v.startswith("gs://"):
            uri = v
        elif os.path.exists(v):
            bname = f"source_cache/{os.path.basename(v)}"
            uri   = (f"gs://{gcs.bucket_name}/{bname}"
                     if gcs.file_exists(bname)
                     else gcs.upload_file(v, bname))
        if uri:
            item["uri"] = uri
            valid_plan.append(item)
        else:
            print(f"[Assembly] Cannot resolve {v}, skipping.")

    if not valid_plan:
        print("[Assembly] No valid clips to assemble.")
        return None, []

    # ── Log final sequence ─────────────────────────────────────────────────
    total_dur = sum(item.get("duration", 0) for item in valid_plan)
    print(f"[Assembly] Final sequence (~{total_dur:.1f}s total):")
    for i, item in enumerate(valid_plan, 1):
        print(f"  {i}. order={item.get('narrative_order','?')} | "
              f"{item.get('duration', 0):.1f}s | "
              f"{item.get('description','')[:55]} | "
              f"{item['uri'].split('/')[-1]}")

    # ── Submit concat job ──────────────────────────────────────────────────
    uris            = [item["uri"] for item in valid_plan]
    out_dir_blob    = f"runs/{run_id}/outputs/"
    out_uri_dir     = f"gs://{gcs.bucket_name}/{out_dir_blob}"
    key             = os.path.splitext(os.path.basename(output_filename))[0]
    final_path      = f"{out_uri_dir}{key}.mp4"

    print(f"[Assembly] Concat job → {final_path}")
    job = tm.concat_clips(uris, out_uri_dir, output_filename=key)

    if job and tm.wait_for_job(job):
        print(f"[Assembly] ✓ Complete: {final_path}")
        return final_path, [item["path"] for item in valid_plan]

    print("[Assembly] ✗ Concat job failed.")
    return None, []
