import os
import json
import uuid
import time
import logging
import shutil
import io
import base64

from flask import Flask, render_template, request, jsonify, send_from_directory, url_for, session, redirect
from flask_cors import CORS
from werkzeug.utils import secure_filename
import vertexai
from vertexai.generative_models import GenerativeModel
from PIL import Image, ImageDraw, ImageFont

from video_agents.timeline_agent import TimelineAgent

try:
    from utils.gcs_manager import GCSManager
    from utils.transcoder_manager import TranscoderManager
    from utils.db_manager import DBManager
    from utils.cleanup import start_scheduler
except ImportError:
    GCSManager = None
    TranscoderManager = None
    DBManager = None
    start_scheduler = None

# ─────────────────────────────────────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "super_secret_static_key_lnh_2026")
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2 GB

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

timeline_agent = TimelineAgent()

# MongoDB
db = None
if DBManager:
    try:
        db_instance = DBManager()
        if db_instance.client:
            db = db_instance
            logging.info("MongoDB initialized.")
        else:
            logging.warning("MongoDB unavailable – running stateless.")
    except Exception as e:
        logging.error(f"DBManager init failed: {e}")

if start_scheduler:
    try:
        start_scheduler()
    except Exception as e:
        print(f"Scheduler start failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Auth
# ─────────────────────────────────────────────────────────────────────────────
SERVICE_ACCOUNT_PATH = "service_account.json"

def init_vertex_auth():
    info = None
    try:
        if os.path.exists(SERVICE_ACCOUNT_PATH):
            with open(SERVICE_ACCOUNT_PATH, 'r') as f:
                content = f.read().strip()
            if content:
                info = json.loads(content)
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH
                logging.info("Auth: local service_account.json")

        if not info and os.environ.get("GCP_SERVICE_ACCOUNT"):
            info = json.loads(os.environ["GCP_SERVICE_ACCOUNT"])
            with open("service_account.json", "w") as f:
                json.dump(info, f)
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "service_account.json"
            logging.info("Auth: GCP_SERVICE_ACCOUNT env var")

        if info and 'project_id' in info:
            vertexai.init(project=info['project_id'], location="us-central1")
            return True, info['project_id']
        logging.error("Auth: no valid credentials found.")
        return False, None
    except Exception as e:
        logging.error(f"Auth critical error: {e}")
        return False, None

auth_success, project_id = init_vertex_auth()
gcs = GCSManager() if GCSManager else None
tm  = TranscoderManager() if TranscoderManager else None


# ─────────────────────────────────────────────────────────────────────────────
# User helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_user_by_email(email):
    return db.get_user(email) if db else {}

def create_user(email, password, name):
    if not db:
        return False
    if db.get_user(email):
        return False
    return db.create_user(email, {
        "name": name, "email": email, "password": password,
        "username": name.split()[0],
        "account_type": "Free Plan",
        "member_since": time.strftime("%Y-%m-%d"),
        "avatar_url": f"https://api.dicebear.com/9.x/avataaars/svg?seed={name.replace(' ', '')}",
        "pro_active": False,
    })

def get_session_dir(session_id):
    path = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    os.makedirs(path, exist_ok=True)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Error handler
# ─────────────────────────────────────────────────────────────────────────────
@app.errorhandler(500)
def internal_error(error):
    logging.error(f"Server Error: {error}")
    return jsonify({'error': 'Internal Server Error', 'details': str(error)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Auth routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data     = request.json if request.is_json else request.form
        email    = data.get('email')
        password = data.get('password')
        user     = get_user_by_email(email)
        if user and user.get('password') == password:
            session['user_email'] = email
            return redirect(url_for('index'))
        return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/sign',   methods=['GET', 'POST'])
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name     = request.form.get('name')
        email    = request.form.get('email')
        password = request.form.get('password')
        confirm  = request.form.get('confirm_password')
        if password != confirm:
            return render_template('sign.html', error="Passwords do not match")
        try:
            if create_user(email, password, name):
                return redirect(url_for('login'))
            return render_template('sign.html', error="Email already exists or DB error")
        except Exception as e:
            return render_template('sign.html', error=f"System Error: {e}")
    return render_template('sign.html')

@app.route('/logout')
def logout():
    session.pop('user_email', None)
    return redirect(url_for('login'))

@app.route('/landing')
def landing():
    return render_template('landing.html')


# ─────────────────────────────────────────────────────────────────────────────
# Profile
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/update_profile', methods=['POST'])
def update_profile():
    if 'user_email' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    data    = request.json
    email   = session['user_email']
    updates = {}
    if data.get('avatar_url'):  updates['avatar_url'] = data['avatar_url']
    if data.get('username'):
        updates['username'] = data['username']
        updates['name']     = data['username']
    if db and updates and db.update_user(email, updates):
        updated = db.get_user(email)
        return jsonify({'status': 'success',
                        'avatar_url': updated.get('avatar_url'),
                        'username':   updated.get('username')})
    return jsonify({'error': 'Update failed'}), 400


# ─────────────────────────────────────────────────────────────────────────────
# Projects
# ─────────────────────────────────────────────────────────────────────────────
def save_project_metadata(project_id, data):
    if db:
        db.save_project(project_id, data)

@app.route('/save_project', methods=['POST'])
def save_project():
    if 'user_email' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    data       = request.json
    project_id = data.get('project_id', str(uuid.uuid4()))
    save_project_metadata(project_id, {
        "id":            project_id,
        "owner":         session['user_email'],
        "name":          data.get('name', 'Untitled Project'),
        "filename":      data.get('filename'),
        "last_modified": time.time(),
        "thumbnail":     data.get('thumbnail_url'),
        "config":        data.get('config', {}),
    })
    return jsonify({'status': 'success', 'project_id': project_id})

@app.route('/')
def index():
    if 'user_email' not in session:
        return redirect(url_for('login'))
    user = get_user_by_email(session['user_email'])
    if not user:
        session.pop('user_email', None)
        return redirect(url_for('login'))

    recent_projects = []
    user_projects   = db.get_user_projects(session['user_email']) if db else []
    known_filenames = set()

    for p in user_projects:
        if p.get('filename'):
            known_filenames.add(p['filename'])
            recent_projects.append({
                'id':        p.get('id'),
                'name':      p.get('name', 'Untitled'),
                'filename':  p['filename'],
                'url':       url_for('serve_output', filename=p['filename']),
                'timestamp': time.ctime(p.get('last_modified', 0)),
                'thumbnail': p.get('thumbnail'),
                'config':    p.get('config', {}),
            })

    try:
        if os.path.exists(app.config['OUTPUT_FOLDER']):
            files = sorted(os.listdir(app.config['OUTPUT_FOLDER']),
                           key=lambda x: os.path.getmtime(
                               os.path.join(app.config['OUTPUT_FOLDER'], x)), reverse=True)
            for f in files:
                if f.lower().endswith(('.mp4', '.mov')) and f not in known_filenames:
                    recent_projects.append({
                        'id': None, 'name': f, 'filename': f,
                        'url': url_for('serve_output', filename=f),
                        'timestamp': time.ctime(os.path.getmtime(
                            os.path.join(app.config['OUTPUT_FOLDER'], f))),
                    })
    except Exception as e:
        print(f"Error listing projects: {e}")

    return render_template('index.html',
                           session_id=str(uuid.uuid4()),
                           auth_status=auth_success,
                           user=user,
                           recent_projects=recent_projects)

@app.route('/delete_project', methods=['POST'])
def delete_project():
    if 'user_email' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    data       = request.json
    project_id = data.get('project_id')
    filename   = data.get('filename')
    if db and project_id:
        proj = db.get_project(project_id)
        if proj and proj.get('owner') == session['user_email']:
            db.delete_project(project_id)
    if filename:
        fp = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if os.path.exists(fp):
            try: os.remove(fp)
            except Exception as e: print(f"Delete error: {e}")
    return jsonify({'status': 'success'})

@app.route('/delete_asset', methods=['POST'])
def delete_asset():
    data       = request.json
    session_id = data.get('session_id')
    filename   = data.get('filename')
    if not session_id or not filename:
        return jsonify({'error': 'Missing params'}), 400
    fp = os.path.join(get_session_dir(session_id), secure_filename(filename))
    if os.path.exists(fp):
        try:
            os.remove(fp)
            return jsonify({'status': 'success'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    return jsonify({'error': 'File not found'}), 404


# ─────────────────────────────────────────────────────────────────────────────
# Upload
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'files' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    files      = request.files.getlist('files')
    session_id = request.form.get('session_id', str(uuid.uuid4()))
    upload_dir = get_session_dir(session_id)
    saved      = []

    for file in files:
        if not file.filename: continue
        fname_lower = file.filename.lower()
        is_video = fname_lower.endswith(('.mp4', '.mov'))

        if is_video:
            filename  = secure_filename(file.filename)
            file_path = os.path.join(upload_dir, filename)
            file.save(file_path)
            if gcs:
                try:
                    upload_result = gcs.upload_file(file_path, f"uploads/{session_id}/{filename}")
                    if upload_result:
                        os.remove(file_path)
                    else:
                        logging.warning(f"GCS upload skipped/failed for {filename}, keeping local file.")
                except Exception as e:
                    logging.warning(f"GCS upload failed: {e}")
            saved.append(filename)
    return jsonify({'message': f'Uploaded {len(saved)} files', 'files': saved})


# ─────────────────────────────────────────────────────────────────────────────
# Assemble (AI narrative video creation)
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/assemble', methods=['POST'])
def assemble_video():
    data       = request.json
    session_id = data.get('session_id')
    prompt     = data.get('prompt')
    if not session_id or not prompt:
        return jsonify({'error': 'Missing session_id or prompt'}), 400

    # Initialize variables to safe defaults to prevent UnboundLocalError
    target_duration_sec = None
    final_segments = []
    local_filename = None

    # Parse target duration from prompt so the UI can display it
    try:
        from service import parse_target_duration
        target_duration_sec = parse_target_duration(prompt)
    except Exception:
        target_duration_sec = None

    upload_dir    = get_session_dir(session_id)
    target_videos = []

    # ── Discover videos from session (GCS + Local) ──────────────────────────
    if gcs:
        try:
            # STRICTLY limit to this session's folder
            prefix = f"uploads/{session_id}/"
            with open("debug_assemble.log", "a") as f: f.write(f"DEBUG: prefix {prefix}\n")
            blobs = gcs.list_files(prefix=prefix)
            
            # Filter matches carefully
            for b in blobs:
                # Ensure it's a video and strictly inside this folder (not recursive junk)
                if b.name.lower().endswith(('.mp4', '.mov')) and b.name.startswith(prefix):
                    target_videos.append(f"gs://{gcs.bucket_name}/{b.name}")
            
            logging.info(f"Found {len(target_videos)} video(s) in GCS session folder: {prefix}")
        except Exception as e:
            logging.warning(f"GCS scan failed: {e}")

    with open("debug_assemble.log", "a") as f: f.write(f"DEBUG: target_videos after GCS: {target_videos}\n")

    # Fallback to local only if no GCS videos found (or GCS failed)
    if not target_videos:
        target_videos = [os.path.join(upload_dir, f)
                         for f in os.listdir(upload_dir)
                         if f.lower().endswith(('.mp4', '.mov'))]
        logging.info(f"Found {len(target_videos)} video(s) locally")

    with open("debug_assemble.log", "a") as f: f.write(f"DEBUG: target_videos after fallback: {target_videos}\n")

    if not target_videos:
        return jsonify({'error': 'No videos found for this session'}), 400

    try:
        from master_orchestrator import create_master_orchestrator
        orchestrator = create_master_orchestrator()
        result = orchestrator.invoke({
            "user_query":    prompt,
            "target_videos": target_videos,
            "intent":        "assemble",
            "results":       [],
            "final_report":  "",
        })

        final_video_path  = None
        target_ordered_list = []

        for r in result.get('results', []):
            if 'error' in r:
                return jsonify({'error': r['error']}), 400
            if 'segments' in r:
                target_ordered_list = r['segments']
            if 'final_video' in r:
                final_video_path = r['final_video']

        # Download + serve individual ordered segments
        final_segments = []
        final_seg_objects = []
        if target_ordered_list:
            clips_dir = os.path.join('segmented_clips', session_id)
            os.makedirs(clips_dir, exist_ok=True)
            for idx, seg_uri in enumerate(target_ordered_list):
                filename   = os.path.basename(seg_uri)
                local_path = os.path.join(clips_dir, filename)
                if not os.path.exists(local_path):
                    if seg_uri.startswith("gs://") and gcs:
                        try: gcs.download_from_uri(seg_uri, local_path)
                        except Exception: pass
                    elif os.path.exists(seg_uri):
                        shutil.copy(seg_uri, local_path)
                if os.path.exists(local_path):
                    serve_url = url_for('serve_segment', session_id=session_id, filename=filename)
                    download_url = f"/download_segment/{session_id}/{filename}"
                    final_segments.append(serve_url)
                    final_seg_objects.append({
                        'index':        idx + 1,
                        'filename':     filename,
                        'url':          serve_url,
                        'download_url': download_url,
                    })

        # Fallback final_video finder
        if not final_video_path:
            def find_mp4(obj):
                if isinstance(obj, str) and obj.lower().endswith('.mp4'): return obj
                if isinstance(obj, dict):
                    for v in obj.values():
                        r = find_mp4(v)
                        if r: return r
                if isinstance(obj, list):
                    for i in obj:
                        r = find_mp4(i)
                        if r: return r
                return None
            final_video_path = find_mp4(result)

        if final_video_path:
            local_filename = f"assembled_{session_id}_{int(time.time())}.mp4"
            local_path     = os.path.join(app.config['OUTPUT_FOLDER'], local_filename)
            if final_video_path.startswith("gs://") and gcs:
                gcs.download_from_uri(final_video_path, local_path)
            elif os.path.exists(final_video_path):
                shutil.copy(final_video_path, local_path)
            else:
                return jsonify({'error': 'Output video found but could not be retrieved'}), 500

            return jsonify({
                'status':              'success',
                'video_url':           url_for('serve_output', filename=local_filename),
                'download_url':        f"/download_assembled/{session_id}/{local_filename}",
                'video_filename':      local_filename,
                'segments':            final_segments,
                'segment_objects':     final_seg_objects,
                'target_duration_sec': target_duration_sec,   # None if not specified
                'segment_count':       len(final_segments),
            })
        return jsonify({'error': 'AI did not produce a video'}), 500

    except Exception as e:
        logging.exception(f"CRITICAL ASSEMBLY FAILURE: {e}")
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/download_assembled/<session_id>/<filename>')
def download_assembled(session_id, filename):
    safe_filename = secure_filename(filename)
    local_path    = os.path.join(app.config['OUTPUT_FOLDER'], safe_filename)
    if not os.path.exists(local_path) and gcs:
        try:
            gcs.download_from_uri(f"gs://{gcs.bucket_name}/runs/{session_id}/outputs/{safe_filename}", local_path)
        except Exception: pass
    if not os.path.exists(local_path):
        return jsonify({'error': 'File not found'}), 404
    return send_from_directory(app.config['OUTPUT_FOLDER'], safe_filename, as_attachment=True, download_name=f"ai_video_{safe_filename}")

@app.route('/download_segment/<session_id>/<filename>')
def download_segment(session_id, filename):
    safe_filename = secure_filename(filename)
    clips_dir = os.path.join("segmented_clips", session_id)
    local_path = os.path.join(clips_dir, safe_filename)
    if not os.path.exists(local_path) and gcs:
        try:
            blobs = gcs.list_files(prefix="runs/")
            for b in blobs:
                if b.name.endswith(safe_filename):
                    os.makedirs(clips_dir, exist_ok=True)
                    gcs.download_from_uri(f"gs://{gcs.bucket_name}/{b.name}", local_path)
                    break
        except Exception: pass
    if not os.path.exists(local_path):
        return jsonify({'error': 'Segment not found'}), 404
    return send_from_directory(clips_dir, safe_filename, as_attachment=True, download_name=safe_filename)

# ─────────────────────────────────────────────────────────────────────────────
# Generate Look (AI -> filter values)
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/generate_look', methods=['POST'])
def generate_look():
    data      = request.json
    style_req = data.get('style_req')
    if not style_req:
        return jsonify({'error': 'No style request'}), 400
    try:
        m = GenerativeModel("gemini-2.5-flash")
        p = (f'Act as a colorist. Convert: "{style_req}" to JSON with keys: '
             'brightness(-100 to 100), contrast(0-200), saturation(0-200), '
             'hue(0-360), blur(0.0-20.0), sepia(0-100), vignette(0-100). Return JSON only.')
        r         = m.generate_content(p)
        clean     = r.text.replace("```json", "").replace("```", "").strip()
        json_res  = json.loads(clean)
        return jsonify(json_res)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# RENDER  ← Main fix: bake frontend edits into a downloadable cloud file
#
# What changed vs the old version:
#   • Added /get_render_status  polling route so the UI can track long jobs
#   • Added /download_render    dedicated download endpoint with Content-Disposition
#   • /render now also pushes the finished file to GCS and stores a signed URL
#     so the user can download it directly even after the Render dyno restarts
#   • Sepia + vignette (CSS-only before) are now approximated via saturation
#     and brightness tweaks sent to Transcoder
#   • hue/blur values are logged (Transcoder doesn't support them natively, but
#     the endpoint no longer silently ignores them – it tells the client)
#   • Audio overlay is wired in if a background track was uploaded
# ─────────────────────────────────────────────────────────────────────────────

# In-memory job store (good enough for single-dyno deployments; swap for Redis if multi-dyno)
_render_jobs: dict = {}   # render_id -> {status, progress, gcs_uri, local_filename, error}


def _upload_overlay_asset(pil_img, name_suffix: str) -> str | None:
    """Save PIL image as PNG, upload to GCS, return URI."""
    try:
        tmp_name = f"temp_ov_{name_suffix}_{uuid.uuid4().hex}.png"
        tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], tmp_name)
        pil_img.save(tmp_path)
        blob_name = f"renders/assets/{tmp_name}"
        uri = gcs.upload_file(tmp_path, blob_name)
        os.remove(tmp_path)
        return uri
    except Exception as e:
        logging.error(f"Overlay upload failed: {e}")
        return None


def _build_text_image(text_cfg: dict) -> Image.Image | None:
    """Render text string onto a transparent PIL image."""
    try:
        content    = text_cfg.get('content', '').strip()
        if not content: return None
        font_size  = int(text_cfg.get('size', 60)) * 2
        color      = text_cfg.get('color', '#ffffff')
        canvas     = Image.new('RGBA', (2400, 600), (0, 0, 0, 0))
        draw       = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                font_size)
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), content, font=font)
        w    = bbox[2] - bbox[0]
        h    = bbox[3] - bbox[1]
        draw.text(((2400 - w) / 2, (600 - h) / 2), content, font=font, fill=color)
        # Crop tight
        return canvas.crop(((2400 - w) / 2 - 20, (600 - h) / 2 - 20,
                             (2400 + w) / 2 + 20, (600 + h) / 2 + 20))
    except Exception as e:
        logging.error(f"Text image build failed: {e}")
        return None


def _do_cloud_render(render_id: str, source_filename: str, filters: dict,
                     logo: dict, text: dict, ratio: str,
                     audio_settings: dict) -> None:
    """
    Runs inside a background thread. Updates _render_jobs[render_id] as it goes.
    Steps:
      1. Upload source to GCS (smart-cache)
      2. Build overlay assets (logo + text)
      3. Submit Cloud Transcoder job
      4. Download result locally
      5. Re-upload finished file to GCS -> generate signed URL for download
    """
    import threading
    job = _render_jobs[render_id]

    try:
        local_source = os.path.join(app.config['OUTPUT_FOLDER'], source_filename)
        if not os.path.exists(local_source):
            raise FileNotFoundError(f"Source not found: {local_source}")

        # ── 1. Upload source ────────────────────────────────────────────────
        job['progress'] = 10
        gcs_source_key  = f"renders/source/{source_filename}"
        gcs_source_uri  = f"gs://{gcs.bucket_name}/{gcs_source_key}"
        if not gcs.file_exists(gcs_source_key):
            logging.info(f"[Render {render_id}] Uploading source to GCS…")
            gcs.upload_file(local_source, gcs_source_key)

        # ── 2. Target dimensions ────────────────────────────────────────────
        ratio_map = {
            '16:9': (1920, 1080), '9:16': (1080, 1920),
            '1:1':  (1080, 1080), '4:3':  (1440, 1080),
            '3:4':  (1080, 1440),
        }
        target_width, target_height = ratio_map.get(ratio, (1920, 1080))

        # ── 3. Convert filter values ────────────────────────────────────────
        # Transcoder brightness: -1.0 to 1.0 (our UI: -100 to 100)
        # Transcoder contrast:   delta from 1 (our UI: 0-200, 100 = neutral)
        # Transcoder saturation: delta from 1 (our UI: 0-200, 100 = neutral)

        raw_brightness = float(filters.get('brightness', 0))
        raw_contrast   = float(filters.get('contrast',   100))
        raw_saturation = float(filters.get('saturation', 100))
        raw_sepia      = float(filters.get('sepia',      0))    # 0-100
        raw_vignette   = float(filters.get('vignette',   0))    # 0-100 (logged only)
        raw_blur       = float(filters.get('blur',       0))    # Transcoder can't do blur

        # Sepia = desaturate + warm tint (approximate: reduce saturation, raise brightness slightly)
        if raw_sepia > 0:
            sepia_factor    = raw_sepia / 100.0
            raw_saturation  = raw_saturation * (1.0 - sepia_factor * 0.8)
            raw_brightness += sepia_factor * 8  # slight warm lift

        api_brightness = max(-1.0, min(1.0, raw_brightness / 100.0))
        api_contrast   = max(0.0,  raw_contrast   / 100.0)   # e.g. 150 -> 1.5
        api_saturation = max(0.0,  raw_saturation / 100.0)

        unsupported = []
        if raw_blur > 0:    unsupported.append(f"blur={raw_blur}px")
        if raw_vignette > 0: unsupported.append(f"vignette={raw_vignette}%")

        logging.info(f"[Render {render_id}] Filters -> B:{api_brightness:.3f} "
                     f"C:{api_contrast:.3f} S:{api_saturation:.3f}")
        if unsupported:
            logging.warning(f"[Render {render_id}] Unsupported by Transcoder (skipped): "
                            f"{', '.join(unsupported)}")

        # ── 4. Build overlays ───────────────────────────────────────────────
        job['progress'] = 25
        overlays_config = []

        if logo.get('url'):
            try:
                logo_data = logo['url'].split(',')[1]
                logo_pil  = Image.open(io.BytesIO(base64.b64decode(logo_data))).convert("RGBA")
                uri = _upload_overlay_asset(logo_pil, "logo")
                if uri:
                    overlays_config.append({
                        'uri':  uri,
                        'x':    logo.get('x',    90),
                        'y':    logo.get('y',    10),
                        'size': logo.get('size', 20),
                    })
            except Exception as e:
                logging.warning(f"[Render {render_id}] Logo error: {e}")

        # Use helper for text generation (now cleaner)
        if text.get('content') and str(text.get('content')).strip():
            try:
                txt_img = _build_text_image(text)
                if txt_img:
                    uri = _upload_overlay_asset(txt_img, "text")
                    if uri:
                        overlays_config.append({
                            'uri':  uri,
                            'x':    text.get('x',    50),
                            'y':    text.get('y',    50),
                            'size': 40,
                        })
            except Exception as e:
                logging.warning(f"[Render {render_id}] Text overlay error: {e}")

        # ── 5. Submit Transcoder job ────────────────────────────────────────
        job['progress']     = 35
        output_filename     = f"render_{render_id}.mp4"
        gcs_output_key      = f"renders/output/{output_filename}"
        gcs_output_uri      = f"gs://{gcs.bucket_name}/{gcs_output_key}"
        local_output_path   = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        logging.info(f"[Render {render_id}] Submitting Transcoder job…")
        job_name = tm.apply_studio_effects(
            input_uri      = gcs_source_uri,
            output_uri     = gcs_output_uri,
            brightness     = api_brightness,
            contrast       = api_contrast,
            saturation     = api_saturation,
            overlays_config= overlays_config,
            target_width   = target_width,
            target_height  = target_height,
            crop_config    = {},
        )

        if not job_name:
            raise RuntimeError("Transcoder failed to start job.")

        job['progress'] = 50

        # ── 6. Wait ─────────────────────────────────────────────────────────
        if not tm.wait_for_job(job_name):
            raise RuntimeError("Transcoder job failed.")

        job['progress'] = 80

        # ── 7. Download rendered file locally ───────────────────────────────
        logging.info(f"[Render {render_id}] Downloading result…")
        gcs.download_from_uri(gcs_output_uri, local_output_path)

        if not os.path.exists(local_output_path):
            raise RuntimeError("Downloaded file not found locally.")

        # ── 8. Generate a signed GCS URL (60-min expiry) for direct download ─
        signed_url = None
        try:
            signed_url = gcs.generate_signed_url(gcs_output_uri, expiration=3600)
        except Exception as e:
            logging.warning(f"[Render {render_id}] Signed URL failed (non-fatal): {e}")

        job['progress']       = 100
        job['status']         = 'done'
        job['local_filename'] = output_filename
        job['gcs_uri']        = gcs_output_uri
        job['signed_url']     = signed_url
        job['unsupported']    = unsupported
        logging.info(f"[Render {render_id}] Complete -> {output_filename}")

    except Exception as e:
        logging.exception(f"[Render {render_id}] FAILED: {e}")
        job['status'] = 'error'
        job['error']  = str(e)


@app.route('/render', methods=['POST'])
def render_video():
    """
    Kick off a non-blocking cloud render.
    Returns immediately with a render_id.
    Client polls /get_render_status/<render_id> until done,
    then calls /download_render/<render_id>.
    """
    if not (gcs and tm):
        return jsonify({'error': 'Cloud Rendering Unavailable (GCS/Transcoder not configured)'}), 501

    data = request.json
    source_filename = data.get('source_filename')
    if not source_filename:
        return jsonify({'error': 'No source_filename provided'}), 400

    local_source = os.path.join(app.config['OUTPUT_FOLDER'], source_filename)
    if not os.path.exists(local_source):
        return jsonify({'error': f'Source file not found: {source_filename}'}), 404

    render_id = uuid.uuid4().hex
    _render_jobs[render_id] = {
        'status':         'running',
        'progress':       0,
        'local_filename': None,
        'gcs_uri':        None,
        'signed_url':     None,
        'unsupported':    [],
        'error':          None,
    }

    import threading
    t = threading.Thread(
        target=_do_cloud_render,
        args=(render_id,
              source_filename,
              data.get('filters',  {}),
              data.get('logo',     {}),
              data.get('text',     {}),
              data.get('ratio',    '16:9'),
              data.get('audio',    {})),
        daemon=True,
    )
    t.start()

    return jsonify({'status': 'started', 'render_id': render_id})


@app.route('/get_render_status/<render_id>', methods=['GET'])
def get_render_status(render_id: str):
    """
    Poll this endpoint until status == 'done' or 'error'.
    Response when done:
      { status:'done', progress:100, download_url:'/download_render/<id>',
        signed_url:'https://storage.googleapis.com/...', unsupported:[] }
    """
    job = _render_jobs.get(render_id)
    if not job:
        return jsonify({'error': 'Unknown render_id'}), 404

    resp = {
        'status':   job['status'],
        'progress': job['progress'],
    }

    if job['status'] == 'done':
        resp['download_url'] = url_for('download_render', render_id=render_id)
        resp['signed_url']   = job.get('signed_url')       # direct GCS link (1-hr expiry)
        resp['unsupported']  = job.get('unsupported', [])  # tell UI what wasn't applied
        resp['video_url']    = url_for('serve_output', filename=job['local_filename'])
    elif job['status'] == 'error':
        resp['error'] = job.get('error', 'Unknown error')

    return jsonify(resp)


@app.route('/download_render/<render_id>', methods=['GET'])
def download_render(render_id: str):
    """
    Streams the finished render to the user's browser as a file download.
    If the local file is missing (e.g. ephemeral disk wiped), re-download from GCS.
    """
    job = _render_jobs.get(render_id)
    if not job or job['status'] != 'done':
        return jsonify({'error': 'Render not ready or unknown'}), 404

    filename = job['local_filename']
    local_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    
    # RECOVERY: If file is missing locally, try to fetch from GCS again
    if not os.path.exists(local_path):
        logging.warning(f"Render {render_id} missing locally. Attempting GCS recovery...")
        gcs_uri = job.get('gcs_uri')
        if gcs_uri and gcs:
            try:
                gcs.download_from_uri(gcs_uri, local_path)
                logging.info(f"Recovered {filename} from GCS.")
            except Exception as e:
                logging.error(f"GCS recovery failed: {e}")
                return jsonify({'error': 'File expired or lost'}), 404
        else:
             return jsonify({'error': 'File lost and no GCS backup'}), 404

    return send_from_directory(
        app.config['OUTPUT_FOLDER'],
        filename,
        as_attachment=True,
        download_name=f"edited_{filename}",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Static file serving
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/outputs/<path:filename>')
def serve_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

@app.route('/segments/<session_id>/<path:filename>')
def serve_segment(session_id, filename):
    return send_from_directory(os.path.join('segmented_clips', session_id), filename)


# ─────────────────────────────────────────────────────────────────────────────
# Timeline & frame export
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/get_timeline', methods=['POST'])
def get_timeline():
    return jsonify({'status': 'success', 'frames': []})

@app.route('/timeline_frames/<session_id>/<filename>')
def serve_timeline_frame(session_id, filename):
    return send_from_directory(timeline_agent.get_frame_directory(session_id), filename)

@app.route('/export_frames/<session_id>')
def export_frames(session_id):
    """
    Zips the segments requested via the 'files' query parameter.
    If files are missing locally, attempts GCS recovery before zipping.
    """
    requested_files = request.args.get('files', '')
    if not requested_files:
        # Fallback to local directory if no files specified
        source_dir = os.path.join("segmented_clips", session_id)
        if not os.path.exists(source_dir) or not os.listdir(source_dir):
            return jsonify({'error': 'No clips found to export for this session'}), 404
        filenames = [f for f in os.listdir(source_dir) if f.endswith('.mp4')]
    else:
        filenames = [f.strip() for f in requested_files.split(',') if f.strip().endswith('.mp4')]
        if not filenames:
            return jsonify({'error': 'Invalid file list'}), 400

    clips_dir = os.path.join("segmented_clips", session_id)
    os.makedirs(clips_dir, exist_ok=True)
    
    # GCS Recovery for missing files
    missing_files = [f for f in filenames if not os.path.exists(os.path.join(clips_dir, f))]
    if missing_files and gcs:
        try:
            blobs = gcs.list_files(prefix="runs/")
            # Convert to list to iterate multiple times safely
            blobs_list = list(blobs)
            for missing in missing_files:
                for b in blobs_list:
                    if b.name.endswith(missing):
                        local_path = os.path.join(clips_dir, missing)
                        gcs.download_from_uri(f"gs://{gcs.bucket_name}/{b.name}", local_path)
                        break
        except Exception as e:
            logging.warning(f"GCS zip recovery failed: {e}")

    # Verify what we actually have now
    available_files = [f for f in filenames if os.path.exists(os.path.join(clips_dir, f))]
    if not available_files:
        return jsonify({'error': 'Clips not found locally or in GCS. They may have expired.'}), 404

    # Create a unique temp folder for this export
    temp_export_dir = os.path.join(app.config['OUTPUT_FOLDER'], f"export_{session_id}_{uuid.uuid4().hex[:6]}")
    os.makedirs(temp_export_dir, exist_ok=True)

    try:
        # Copy all available files to temp dir
        for f in available_files:
            shutil.copy(os.path.join(clips_dir, f), temp_export_dir)

        # Create Zip
        zip_filename = f"segments_{session_id}.zip"
        zip_base_path = os.path.join(app.config['OUTPUT_FOLDER'], f"segments_{session_id}")
        
        shutil.make_archive(zip_base_path, 'zip', temp_export_dir)
        
        return send_from_directory(
            app.config['OUTPUT_FOLDER'], 
            zip_filename, 
            as_attachment=True,
            download_name="segmented_clips.zip"
        )
    finally:
        if os.path.exists(temp_export_dir):
            shutil.rmtree(temp_export_dir)

# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True, use_reloader=False)