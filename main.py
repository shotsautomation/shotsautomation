import asyncio
import datetime
import json
import math
import os
import random
import tempfile
import textwrap
import time
from pathlib import Path

import edge_tts
import numpy as np
import requests
from dotenv import load_dotenv
from gtts import gTTS
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from moviepy.editor import (
    AudioFileClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_audioclips,
    concatenate_videoclips,
)
from moviepy.audio.fx.all import audio_loop
from PIL import Image, ImageDraw, ImageFont

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

load_dotenv()

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_W, VIDEO_H = 1080, 1920

# Rotates automatically across viral Psychology + Trending Humor themes
TOPIC_THEMES = [
    ("Psychology & Trending Relatable Dark Humor", False),
    ("Funny Human Behavior & Weird Brain Glitches", False),
    ("Dark Psychology Mind Tricks with Sharp Witty Punchlines", False),
    ("Unspoken Social Rules & Hilarious Overthinking Truths", False),
    ("Power Dynamics & Savage Psychological Comebacks", False),
    ("Cognitive Biases & Hilarious Everyday Mental Traps", False),
]


def _ig_graph_base(token: str) -> str:
    """Use graph.instagram.com for Instagram Login tokens (IG...) and graph.facebook.com for Facebook tokens (EAA...)."""
    return "https://graph.instagram.com/v21.0" if token.startswith("IG") else "https://graph.facebook.com/v21.0"


def fetch_top_performers() -> list[str]:
    """Fetch recent YouTube Shorts and Instagram Reels performance so Gemini can double down on winning topics."""
    insights = []

    # 1. Check last 10 YouTube videos (requires youtube.readonly scope; safely skipped if not granted)
    if all(os.getenv(k) for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")):
        try:
            creds = Credentials(
                token=None,
                refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
                token_uri="https://oauth2.googleapis.com/token",
                client_id=os.environ["YOUTUBE_CLIENT_ID"],
                client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
                scopes=[
                    "https://www.googleapis.com/auth/youtube.upload",
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            )
            youtube = build("youtube", "v3", credentials=creds)
            ch = youtube.channels().list(part="contentDetails", mine=True).execute()
            items = ch.get("items", [])
            if items:
                uploads_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
                pl = youtube.playlistItems().list(part="contentDetails", playlistId=uploads_id, maxResults=10).execute()
                vid_ids = [it["contentDetails"]["videoId"] for it in pl.get("items", [])]
                if vid_ids:
                    vids = youtube.videos().list(part="snippet,statistics", id=",".join(vid_ids)).execute()
                    ranked = sorted(
                        vids.get("items", []),
                        key=lambda v: int(v.get("statistics", {}).get("viewCount", 0)),
                        reverse=True,
                    )
                    for v in ranked[:5]:
                        title = v["snippet"]["title"]
                        views = int(v.get("statistics", {}).get("viewCount", 0))
                        insights.append(f"YouTube: '{title}' ({views} views)")
        except Exception as e:
            print(f"   Skipping YouTube view analytics (safe fallback): {e}")

    # 2. Check last 10 Instagram Reels if configured
    if os.getenv("IG_ACCOUNT_ID") and os.getenv("IG_ACCESS_TOKEN"):
        try:
            ig_id = os.environ["IG_ACCOUNT_ID"]
            token = os.environ["IG_ACCESS_TOKEN"]
            base = _ig_graph_base(token)
            resp = requests.get(
                f"{base}/{ig_id}/media",
                params={"fields": "caption,like_count,comments_count", "limit": 10, "access_token": token},
                timeout=30,
            )
            if resp.ok:
                posts = resp.json().get("data", [])
                ranked = sorted(
                    posts,
                    key=lambda p: int(p.get("like_count", 0)) + int(p.get("comments_count", 0)),
                    reverse=True,
                )
                for p in ranked[:5]:
                    cap = (p.get("caption") or "").splitlines()[0][:80]
                    likes = int(p.get("like_count", 0))
                    if cap:
                        insights.append(f"Instagram: '{cap}' ({likes} likes)")
        except Exception as e:
            print(f"   Skipping Instagram analytics (safe fallback): {e}")

    return insights


def fetch_trending_topics(niche: str) -> list[str]:
    """Find currently trending viral short-form topics in the niche (100% free, safe fallback)."""
    trends = []

    # 1. Try YouTube Data API v3 for top-viewed recent Shorts in this niche (last 14 days)
    if all(os.getenv(k) for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")):
        try:
            creds = Credentials(
                token=None,
                refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
                token_uri="https://oauth2.googleapis.com/token",
                client_id=os.environ["YOUTUBE_CLIENT_ID"],
                client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
                scopes=[
                    "https://www.googleapis.com/auth/youtube.upload",
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            )
            youtube = build("youtube", "v3", credentials=creds)
            since = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
            res = youtube.search().list(
                part="snippet",
                q=f"{niche} #shorts",
                type="video",
                videoDuration="short",
                order="viewCount",
                publishedAfter=since,
                maxResults=5,
            ).execute()
            for item in res.get("items", []):
                title = item.get("snippet", {}).get("title")
                if title:
                    trends.append(f"Trending YouTube Short: '{title}'")
        except Exception as e:
            print(f"   Skipping YouTube trend search (safe fallback): {e}")

    # 2. Free public Reddit top weekly posts fallback (no API key needed)
    if not trends:
        try:
            resp = requests.get(
                "https://www.reddit.com/search.json",
                params={"q": niche, "sort": "top", "t": "week", "limit": 5},
                headers={"User-Agent": "AutoReelsBot/1.0"},
                timeout=15,
            )
            if resp.ok:
                for child in resp.json().get("data", {}).get("children", []):
                    title = child.get("data", {}).get("title")
                    if title:
                        trends.append(f"Trending Topic: '{title[:100]}'")
        except Exception as e:
            print(f"   Skipping public trend fallback: {e}")

    return trends


def log_channel_growth() -> dict:
    """Track YouTube & Instagram channel growth automatically and log to output/growth_log.json."""
    snapshot = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "youtube": None,
        "instagram": None,
    }

    if all(os.getenv(k) for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")):
        try:
            creds = Credentials(
                token=None,
                refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
                token_uri="https://oauth2.googleapis.com/token",
                client_id=os.environ["YOUTUBE_CLIENT_ID"],
                client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
                scopes=[
                    "https://www.googleapis.com/auth/youtube.upload",
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            )
            youtube = build("youtube", "v3", credentials=creds)
            ch = youtube.channels().list(part="statistics,snippet", mine=True).execute()
            items = ch.get("items", [])
            if items:
                stats = items[0].get("statistics", {})
                snapshot["youtube"] = {
                    "channel": items[0].get("snippet", {}).get("title"),
                    "subscribers": int(stats.get("subscriberCount", 0)),
                    "total_views": int(stats.get("viewCount", 0)),
                    "videos": int(stats.get("videoCount", 0)),
                }
                print(
                    f"   [Growth] YouTube ({snapshot['youtube']['channel']}): "
                    f"{snapshot['youtube']['subscribers']} subs | "
                    f"{snapshot['youtube']['total_views']} views | "
                    f"{snapshot['youtube']['videos']} videos"
                )
        except Exception as e:
            print(f"   Skipping YouTube growth stats (safe fallback): {e}")

    if os.getenv("IG_ACCOUNT_ID") and os.getenv("IG_ACCESS_TOKEN"):
        try:
            token = os.environ["IG_ACCESS_TOKEN"]
            base = _ig_graph_base(token)
            resp = requests.get(
                f"{base}/{os.environ['IG_ACCOUNT_ID']}",
                params={"fields": "username,followers_count,media_count", "access_token": token},
                timeout=20,
            )
            if resp.ok:
                d = resp.json()
                snapshot["instagram"] = {
                    "username": d.get("username"),
                    "followers": int(d.get("followers_count", 0)),
                    "posts": int(d.get("media_count", 0)),
                }
                print(
                    f"   [Growth] Instagram (@{snapshot['instagram']['username']}): "
                    f"{snapshot['instagram']['followers']} followers | "
                    f"{snapshot['instagram']['posts']} posts"
                )
        except Exception as e:
            print(f"   Skipping Instagram growth stats (safe fallback): {e}")

    log_file = OUTPUT_DIR / "growth_log.json"
    history = []
    if log_file.exists():
        try:
            history = json.loads(log_file.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(snapshot)
    log_file.write_text(json.dumps(history[-90:], indent=2), encoding="utf-8")
    return snapshot


def list_custom_music_files() -> list[str]:
    """Recursively list all custom MP3/WAV files inside music/ (including any subfolders)."""
    music_dir = Path("music")
    if not music_dir.exists():
        return []
    files = [p for p in list(music_dir.rglob("*.mp3")) + list(music_dir.rglob("*.wav")) if p.is_file()]
    return sorted([p.name for p in files])


def generate_script(
    niche: str,
    top_performers: list[str] | None = None,
    trending_topics: list[str] | None = None,
    music_files: list[str] | None = None,
) -> dict:
    """Generate a viral short-form script using Gemini, guided by channel performance and live trends."""
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    analytics_block = ""
    if top_performers:
        joined = "\n".join(f"    - {line}" for line in top_performers)
        analytics_block += f"""
    Here are the channel's top-performing recent videos by views/engagement:
{joined}
    Analyze what made these topics and hooks get the most views, and double down on those winning patterns without repeating the exact same video.
    """
    if trending_topics:
        joined_trends = "\n".join(f"    - {line}" for line in trending_topics)
        analytics_block += f"""
    Here are the MOST TRENDING viral topics in this niche right now:
{joined_trends}
    Use these live viral trends as inspiration so today's video rides current viewer demand.
    """

    music_instruction = (
        f"Pick the single best matching filename for this script's mood from this exact list: {music_files}"
        if music_files
        else "Pick the best mood match for this script from: dark, aggressive, adrenaline, slowed"
    )

    prompt = f"""
    Create one ultra-engaging, dopamine-releasing, adrenaline-pumping 30-to-40 second vertical short-form video script for the niche: "{niche}".
    {analytics_block}
    Rules:
    - Open with an intense, curiosity-gap 1-sentence hook that grabs attention in the first 2 seconds.
    - Keep every sentence razor-sharp, fast-paced, and dramatic (around 80-100 words total) to maximize watch time and dopamine retention.
    - End with a punchy twist or call-to-action like "Follow before you forget."
    - Provide 6 dramatic, high-energy Pixabay stock video search keywords (1-2 words each) in exact chronological order matching the flow of what the narrator is saying, so the visuals cut rapidly and match the spoken words.
    - Structure the spoken narration as 4-6 short dramatic segments with expressive anime-narrator delivery:
      - Use "whisper" for secret/creepy hooks (like leaning in close: "Listen closely...")
      - Use "heavy" for loud, deep, impactful key revelations
      - Use "excited" for fast, energetic build-up lines
    - Return ONLY valid JSON with these exact keys:
      {{
        "title": "Catchy YouTube Shorts title under 70 chars #Shorts",
        "script": "Full spoken voiceover script with no stage directions or emojis.",
        "segments": [
          {{"style": "whisper", "text": "Opening secret hook line."}},
          {{"style": "excited", "text": "Fast energetic build-up."}},
          {{"style": "heavy", "text": "Loud deep impactful truth."}}
        ],
        "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5", "keyword6"],
        "caption": "Engaging Instagram caption with 5 relevant hashtags",
        "phonk_style": "{music_instruction}"
      }}
    """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    last_err = None
    for attempt in range(3):
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                return json.loads(response.text)
            except Exception as e:
                last_err = e
                print(f"   Gemini {model_name} temporary error (attempt {attempt + 1}): {e}")
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Gemini script generation failed after retries: {last_err}")


def _estimate_word_timings(text: str, total_dur: float) -> list[dict]:
    """Compute realistic punctuation- and length-weighted word timings synced to total_dur."""
    words = text.split()
    if not words:
        return []
    weights = []
    for w in words:
        base = max(2, len(w.strip(".,!?;:\"'")))
        pause = 5.0 if w.endswith((".", "!", "?")) else (2.5 if w.endswith((",", ";", ":")) else 0.0)
        weights.append(base + pause)
    total_w = sum(weights)
    # Slight 0.12s lead-in so captions never appear ahead of spoken audio
    usable_dur = max(0.5, total_dur - 0.18)
    cursor = 0.12
    timings = []
    for w, wt in zip(words, weights):
        dur = usable_dur * (wt / total_w)
        timings.append({"word": w, "start": cursor, "end": cursor + dur})
        cursor += dur
    return timings


VOICE_STYLE_PRESETS = {
    "whisper": {"pitch": "-16Hz", "rate": "-6%", "volume": "-12%"},
    "excited": {"pitch": "-3Hz", "rate": "+16%", "volume": "+15%"},
    "heavy": {"pitch": "-14Hz", "rate": "+4%", "volume": "+30%"},
}


async def _synth_single_segment(text: str, voice: str, style: str, seg_path: Path) -> list[dict]:
    """Synthesize one expressive voiceover segment with style-specific pitch/speed/loudness."""
    preset = VOICE_STYLE_PRESETS.get(style, VOICE_STYLE_PRESETS["heavy"])
    voices_to_try = [voice, "en-US-DavisNeural", "en-US-ChristopherNeural", "en-US-GuyNeural"]
    for v in voices_to_try:
        try:
            communicate = edge_tts.Communicate(
                text,
                v,
                pitch=preset["pitch"],
                rate=preset["rate"],
                volume=preset["volume"],
            )
            word_timings = []
            with open(seg_path, "wb") as f:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        f.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        start_s = chunk["offset"] / 10_000_000
                        dur_s = chunk["duration"] / 10_000_000
                        word_timings.append({
                            "word": chunk["text"],
                            "start": start_s,
                            "end": start_s + dur_s,
                        })
            if seg_path.exists() and seg_path.stat().st_size > 800:
                audio = AudioFileClip(str(seg_path))
                total_dur = audio.duration
                audio.close()
                if not word_timings:
                    return _estimate_word_timings(text, total_dur)
                last_end = max(w["end"] for w in word_timings)
                if last_end > 0 and abs(last_end - total_dur) > 0.20:
                    ratio = total_dur / last_end
                    for w in word_timings:
                        w["start"] *= ratio
                        w["end"] *= ratio
                return word_timings
        except Exception as e:
            print(f"   edge-tts voice {v} ({style}) failed ({e}), trying fallback...")

    # Guaranteed free fallback using gTTS if Microsoft blocks GitHub runner IP
    print(f"   Using free gTTS fallback for segment ({style})...")
    gTTS(text=text, lang="en", slow=False).save(str(seg_path))
    audio = AudioFileClip(str(seg_path))
    total_dur = audio.duration
    audio.close()
    return _estimate_word_timings(text, total_dur)


async def generate_voiceover_and_timings(
    text: str,
    voice: str,
    audio_path: Path,
    segments: list[dict] | None = None,
) -> list[dict]:
    """Generate expressive anime-style heavy/excited/whisper voiceover with exact synced word timings."""
    valid_segments = [
        s for s in (segments or []) if isinstance(s, dict) and str(s.get("text", "")).strip()
    ]
    if not valid_segments:
        valid_segments = [{"style": "heavy", "text": text}]

    seg_clips = []
    all_timings = []
    offset = 0.0
    tmp_dir = audio_path.parent

    for idx, seg in enumerate(valid_segments):
        seg_text = str(seg["text"]).strip()
        seg_style = str(seg.get("style", "heavy")).strip().lower()
        seg_path = tmp_dir / f"seg_{idx}.mp3"
        seg_timings = await _synth_single_segment(seg_text, voice, seg_style, seg_path)

        clip = AudioFileClip(str(seg_path))
        # Extra punch on heavy lines, softer intimate level on whisper lines
        if seg_style == "heavy":
            clip = clip.volumex(1.22)
        elif seg_style == "whisper":
            clip = clip.volumex(0.88)
        else:
            clip = clip.volumex(1.08)

        for w in seg_timings:
            all_timings.append({
                "word": w["word"],
                "start": w["start"] + offset,
                "end": w["end"] + offset,
            })
        offset += clip.duration
        seg_clips.append(clip)

    combined = concatenate_audioclips(seg_clips)
    combined.write_audiofile(str(audio_path), fps=44100, logger=None)
    for c in seg_clips:
        c.close()
    combined.close()
    return all_timings


def group_captions(word_timings: list[dict], words_per_chunk: int = 3) -> list[dict]:
    """Group individual words into punchy 3-word caption chunks."""
    chunks = []
    for i in range(0, len(word_timings), words_per_chunk):
        group = word_timings[i : i + words_per_chunk]
        if not group:
            continue
        chunks.append({
            "text": " ".join(w["word"] for w in group).upper(),
            "start": group[0]["start"],
            "end": group[-1]["end"],
        })
    return chunks


def fetch_stock_videos(keywords: list[str], temp_dir: Path, is_anime: bool = False) -> list[Path]:
    """Download free animated/cinematic HD clips from Pixabay (plus local anime_clips/ on selective anime Reels)."""
    api_key = os.environ["PIXABAY_API_KEY"]
    video_paths = []

    # On selective anime Reels, use custom clips from anime_clips/ folder first if the user added any
    if is_anime:
        anime_dir = Path("anime_clips")
        if anime_dir.exists():
            local_clips = list(anime_dir.glob("*.mp4")) + list(anime_dir.glob("*.mov"))
            if local_clips:
                random.shuffle(local_clips)
                chosen_local = local_clips[:6]
                print(f"   Using {len(chosen_local)} custom anime clips from anime_clips/ folder.")
                return chosen_local

    for idx, kw in enumerate(keywords):
        search_queries = (
            [(f"anime {kw}", "animation"), (kw, "animation"), ("anime cyberpunk", "animation"), (kw, "all")]
            if is_anime
            else [(kw, "animation"), (kw, "all")]
        )
        hits = []
        for q, vtype in search_queries:
            resp = requests.get(
                "https://pixabay.com/api/videos/",
                params={"key": api_key, "q": q, "video_type": vtype, "per_page": 5},
                timeout=30,
            )
            if resp.ok:
                hits = resp.json().get("hits", [])
                if hits:
                    break
        if not hits:
            continue

        hit = random.choice(hits[:3])
        videos = hit.get("videos", {})
        chosen_url = (
            videos.get("medium", {}).get("url")
            or videos.get("large", {}).get("url")
            or videos.get("small", {}).get("url")
        )
        if not chosen_url:
            continue

        clip_path = temp_dir / f"clip_{idx}.mp4"
        with requests.get(chosen_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(clip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        video_paths.append(clip_path)

    if not video_paths:
        fallback_q = "anime neon" if is_anime else "abstract animation"
        resp = requests.get(
            "https://pixabay.com/api/videos/",
            params={"key": api_key, "q": fallback_q, "video_type": "animation", "per_page": 4},
            timeout=30,
        )
        resp.raise_for_status()
        for idx, hit in enumerate(resp.json().get("hits", [])[:3]):
            vids = hit.get("videos", {})
            u = vids.get("medium", {}).get("url") or vids.get("small", {}).get("url")
            if u:
                p = temp_dir / f"fallback_{idx}.mp4"
                with requests.get(u, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(p, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                video_paths.append(p)
    if not video_paths:
        raise RuntimeError("No Pixabay videos found for the generated keywords.")
    return video_paths


def render_caption_image(text: str) -> np.ndarray:
    """Render bold white text with black outline onto a transparent RGBA image using Pillow."""
    img = Image.new("RGBA", (VIDEO_W, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font = None
    for font_path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "arialbd.ttf",
    ]:
        if os.path.exists(font_path):
            font = ImageFont.truetype(font_path, 76)
            break
    if font is None:
        font = ImageFont.load_default()

    wrapped = textwrap.fill(text, width=18)
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center")
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (VIDEO_W - text_w) // 2
    y = (400 - text_h) // 2

    # 3D drop shadow + thick black stroke for depth and pop
    draw.multiline_text(
        (x + 6, y + 8),
        wrapped,
        font=font,
        fill=(0, 0, 0, 190),
        align="center",
        stroke_width=8,
        stroke_fill=(0, 0, 0, 190),
    )
    draw.multiline_text(
        (x, y),
        wrapped,
        font=font,
        fill=(255, 235, 0, 255),
        align="center",
        stroke_width=6,
        stroke_fill=(0, 0, 0, 255),
    )
    return np.array(img)


def get_background_music(temp_dir: Path, duration: float, preferred_style: str | None = None) -> Path | None:
    """Recursively find real audio files inside music/ (including subfolders). No synthetic beats."""
    music_dir = Path("music")
    mood = (preferred_style or "").strip().lower()
    if music_dir.exists():
        audio_exts = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
        tracks = [p for p in music_dir.rglob("*") if p.is_file() and p.suffix.lower() in audio_exts]
        if tracks:
            exact = [t for t in tracks if mood and (mood == t.name.lower() or mood in t.stem.lower())]
            chosen = random.choice(exact) if exact else random.choice(tracks)
            print(f"   Using real phonk track: {chosen}")
            return chosen
        else:
            all_items = [str(p) for p in music_dir.rglob("*")]
            print(f"   No real audio files found in music/ (found: {all_items}). Skipping background music.")
    return None


def assemble_video(
    video_paths: list[Path],
    audio_path: Path,
    captions: list[dict],
    out_path: Path,
    phonk_style: str | None = None,
    is_anime: bool = False,
):
    """Combine animated/anime clips, voiceover, beat-synced 45% phonk track, and butter-smooth eased transitions."""
    voice_audio = AudioFileClip(str(audio_path))
    total_dur = voice_audio.duration
    bg_music_path = get_background_music(audio_path.parent, total_dur, preferred_style=phonk_style)
    if bg_music_path:
        bg_clip = AudioFileClip(str(bg_music_path))
        if bg_clip.duration > total_dur + 4.0:
            # Automatically start from a fresh drop/section on each video for variety
            max_start = bg_clip.duration - total_dur - 1.0
            start_at = random.uniform(0.0, max_start)
            bg_clip = bg_clip.subclip(start_at, start_at + total_dur)
        elif bg_clip.duration < total_dur:
            bg_clip = audio_loop(bg_clip, duration=total_dur)
        else:
            bg_clip = bg_clip.subclip(0, total_dur)
        bg_clip = bg_clip.volumex(0.13).audio_fadein(0.35).audio_fadeout(0.55)
        audio = CompositeAudioClip([voice_audio, bg_clip]).set_duration(total_dur)
    else:
        audio = voice_audio

    # Pre-compute smooth radial vignette mask for cinematic visual depth
    yy, xx = np.ogrid[:VIDEO_H, :VIDEO_W]
    cx, cy = VIDEO_W / 2.0, VIDEO_H / 2.0
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vignette = np.clip(0.84 - 0.32 * (dist ** 1.6), 0.42, 0.84)[..., None]

    per_clip_dur = total_dur / len(video_paths)
    overlap = 0.28 if is_anime else 0.40

    clips = []
    for idx, p in enumerate(video_paths):
        clip = VideoFileClip(str(p)).without_audio()
        needed_dur = per_clip_dur + (overlap if idx > 0 else 0)
        if clip.duration < needed_dur:
            clip = clip.loop(duration=needed_dur)
        else:
            clip = clip.subclip(0, needed_dur)

        # Resize & center-crop to 1080x1920, then apply butter-smooth cosine-eased zoom + cinematic depth vignette
        scale = max(VIDEO_W / clip.w, VIDEO_H / clip.h)
        clip = clip.resize(scale)
        clip = clip.crop(
            x_center=clip.w / 2,
            y_center=clip.h / 2,
            width=VIDEO_W,
            height=VIDEO_H,
        )
        zoom_depth = 0.14 if is_anime else 0.10
        zoom_in = idx % 2 == 0

        def apply_motion_and_depth(get_frame, t, d=needed_dur, z=zoom_depth, zin=zoom_in, v=vignette):
            frame = get_frame(t)
            prog = min(1.0, max(0.0, t / max(0.1, d)))
            eased = 0.5 * (1.0 - math.cos(math.pi * prog))
            zf = 1.0 + z * (eased if zin else (1.0 - eased))
            h, w = frame.shape[:2]
            nh, nw = int(h / zf), int(w / zf)
            y0, x0 = (h - nh) // 2, (w - nw) // 2
            cropped = frame[y0 : y0 + nh, x0 : x0 + nw]
            pil_img = Image.fromarray(cropped).resize((VIDEO_W, VIDEO_H), Image.BILINEAR)
            return (np.array(pil_img) * v).astype(np.uint8)

        clip = clip.fl(apply_motion_and_depth)
        if idx > 0:
            clip = clip.crossfadein(overlap)
        clips.append(clip)

    base_video = concatenate_videoclips(clips, method="compose", padding=-overlap).set_duration(total_dur)

    overlay_clips = [base_video]
    for cap in captions:
        dur = max(0.2, cap["end"] - cap["start"])
        img_arr = render_caption_image(cap["text"])
        txt_clip = (
            ImageClip(img_arr, ismask=False)
            .set_start(cap["start"])
            .set_duration(dur)
            .crossfadein(min(0.10, dur / 3.0))
            .set_position(("center", VIDEO_H * 0.58))
        )
        overlay_clips.append(txt_clip)

    final = CompositeVideoClip(overlay_clips, size=(VIDEO_W, VIDEO_H)).set_audio(audio)
    final.write_videofile(
        str(out_path),
        fps=30,
        codec="libx264",
        audio_codec="aac",
        preset="medium",
        threads=4,
    )
    audio.close()
    final.close()


def upload_to_cloudinary(video_path: Path) -> str:
    """Upload MP4 to Cloudinary free tier to get a public URL for Instagram Graph API."""
    cloud_name = os.environ["CLOUDINARY_CLOUD_NAME"]
    upload_preset = os.environ["CLOUDINARY_UPLOAD_PRESET"]
    url = f"https://api.cloudinary.com/v1_1/{cloud_name}/video/upload"
    with open(video_path, "rb") as f:
        resp = requests.post(
            url,
            data={"upload_preset": upload_preset},
            files={"file": f},
            timeout=180,
        )
    if not resp.ok:
        raise RuntimeError(f"Cloudinary upload failed ({resp.status_code}): {resp.text}")
    return resp.json()["secure_url"]


def upload_to_instagram(video_url: str, caption: str):
    """Publish Reel directly via Instagram Graph API (supports both Instagram Login & Facebook Login tokens)."""
    ig_id = os.environ["IG_ACCOUNT_ID"]
    token = os.environ["IG_ACCESS_TOKEN"]
    base = _ig_graph_base(token)

    # 1. Create media container
    create_resp = requests.post(
        f"{base}/{ig_id}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
            "share_to_feed": "true",
            "access_token": token,
        },
        timeout=60,
    )
    if not create_resp.ok:
        raise RuntimeError(f"Instagram media creation failed ({create_resp.status_code}): {create_resp.text}")
    creation_id = create_resp.json()["id"]

    # 2. Poll until Instagram finishes processing the video
    for _ in range(30):
        status_resp = requests.get(
            f"{base}/{creation_id}",
            params={"fields": "status_code", "access_token": token},
            timeout=30,
        )
        status_resp.raise_for_status()
        status = status_resp.json().get("status_code")
        if status == "FINISHED":
            break
        if status == "ERROR":
            raise RuntimeError(f"Instagram container processing failed: {status_resp.json()}")
        time.sleep(5)

    # 3. Publish Reel
    pub_resp = requests.post(
        f"{base}/{ig_id}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
        timeout=60,
    )
    pub_resp.raise_for_status()
    print(f"[Instagram] Published Reel ID: {pub_resp.json().get('id')}")


def upload_to_youtube(video_path: Path, title: str, description: str):
    """Upload MP4 as a YouTube Short via YouTube Data API v3."""
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:100],
            "description": f"{description}\n\n#Shorts",
            "categoryId": "22",  # People & Blogs
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    print(f"[YouTube] Published Short ID: {response.get('id')}")


def main():
    base_niche = os.getenv("NICHE", "").strip()
    if base_niche and base_niche != "Psychology & Human Behavior Facts":
        niche, is_anime = base_niche, False
    else:
        niche, is_anime = random.choice(TOPIC_THEMES)
    voice = os.getenv("VOICE", "en-US-DavisNeural")

    print(f"0. Selected today's theme: {niche} (anime_mode={is_anime})")
    print("   Tracking channel growth, last 10 videos' views, and live trending topics...")
    log_channel_growth()
    top_performers = fetch_top_performers()
    trending_topics = fetch_trending_topics(niche)
    if top_performers:
        print(f"   Found {len(top_performers)} top-performing examples from your channel.")
    if trending_topics:
        print(f"   Found {len(trending_topics)} live trending topics in '{niche}'.")

    music_files = list_custom_music_files()
    print(f"1. Generating script for theme: {niche}")
    data = generate_script(niche, top_performers=top_performers, trending_topics=trending_topics, music_files=music_files)
    print(f"   Title: {data['title']}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        audio_path = tmp_dir / "voiceover.mp3"
        out_video = OUTPUT_DIR / "reel.mp4"

        print("2. Generating expressive anime-style heavy/excited/whisper voiceover...")
        timings = asyncio.run(
            generate_voiceover_and_timings(data["script"], voice, audio_path, segments=data.get("segments"))
        )
        captions = group_captions(timings, words_per_chunk=2)

        print(f"3. Fetching animated/HD clips from Pixabay (anime_mode={is_anime}) for: {data['keywords']}")
        clips = fetch_stock_videos(data["keywords"], tmp_dir, is_anime=is_anime)

        print("4. Assembling 9:16 vertical Reel with smooth eased transitions, depth vignette, and 45% phonk...")
        assemble_video(clips, audio_path, captions, out_video, phonk_style=data.get("phonk_style"), is_anime=is_anime)
        print(f"   Saved locally to: {out_video}")

        # 5. Upload to Instagram Reels if configured
        if all(os.getenv(k) for k in ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_UPLOAD_PRESET", "IG_ACCOUNT_ID", "IG_ACCESS_TOKEN")):
            print("5. Uploading to Cloudinary & publishing to Instagram Reels...")
            try:
                public_url = upload_to_cloudinary(out_video)
                upload_to_instagram(public_url, data["caption"])
            except Exception as e:
                print(f"   [Instagram Error] {e}")
        else:
            print("5. Skipping Instagram upload (set CLOUDINARY_* and IG_* secrets to enable).")

        # 6. Upload to YouTube Shorts if configured
        if all(os.getenv(k) for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")):
            print("6. Publishing to YouTube Shorts...")
            upload_to_youtube(out_video, data["title"], data["caption"])
        else:
            print("6. Skipping YouTube upload (set YOUTUBE_* secrets to enable).")


if __name__ == "__main__":
    main()
