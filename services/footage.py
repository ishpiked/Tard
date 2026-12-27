"""Read a few stills from an uploaded video without files or external protocols."""
import base64
import io
import time

import av

from services.images import ImageUnavailable, _prepare_image

MAX_VIDEO_SECONDS = 600
NATIVE_SECONDS = 120
_CONTAINERS = {"mp4": "mov", "quicktime": "mov", "webm": "matroska",
               "x-matroska": "matroska", "x-msvideo": "avi"}


def inspect_video(data, mime):
    """Validate the actual stream before sending any provider a file."""
    try:
        with av.open(io.BytesIO(data), format=_CONTAINERS[mime],
                     options={"protocol_whitelist": "pipe"}) as source:
            stream = source.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else (
                (source.duration or 0) / av.time_base
            )
            if not 0 < stream.width * stream.height <= 4096 * 2160:
                raise ImageUnavailable("Please send a smaller video, up to 4K.")
            if not 0 < duration <= MAX_VIDEO_SECONDS:
                raise ImageUnavailable("Please send a video with a readable duration of up to ten minutes.")
            return duration
    except ImageUnavailable:
        raise
    except Exception:
        raise ImageUnavailable("I couldn't open that video. Try an MP4 or WebM clip.") from None


def public_part(part):
    """Remux visual packets only. Keep their original time base and presentation order."""
    header, _, encoded = part["video_url"]["url"].partition(",")
    mime = header.removeprefix("data:video/").removesuffix(";base64")
    if mime not in {"mp4", "quicktime", "webm"}:
        return None
    fmt = "webm" if mime == "webm" else "mp4"
    output = io.BytesIO()
    with av.open(io.BytesIO(base64.b64decode(encoded, validate=True)), format=_CONTAINERS[mime],
                 options={"protocol_whitelist": "pipe"}) as src, av.open(output, mode="w", format=fmt) as dst:
        video = src.streams.video[0]
        track = dst.add_stream_from_template(video)
        track.metadata.clear()
        for i, packet in enumerate(src.demux(video)):
            if i >= 16000 or output.tell() > 20 * 1024 * 1024:
                return None
            if packet.dts is not None:
                packet.stream = track
                dst.mux(packet)
    data = base64.b64encode(output.getbuffer()).decode("ascii")
    return {"type": "video_url", "video_url": {"url": f"data:video/{fmt};base64,{data}"}}


def _frames(url):
    mime, _, encoded = url.partition(",")
    container = _CONTAINERS[mime.removeprefix("data:video/").removesuffix(";base64")]
    data = base64.b64decode(encoded, validate=True)
    deadline = time.monotonic() + 6
    frames = []
    with av.open(io.BytesIO(data), format=container, options={"protocol_whitelist": "pipe"}) as source:
        stream = source.streams.video[0]
        if not 0 < stream.width * stream.height <= 4096 * 2160:
            raise ValueError("Unsupported dimensions")
        stream.thread_count = 1
        stream.codec_context.options = {"max_pixels": str(4096 * 2160)}
        duration = stream.duration or int((source.duration or 0) / av.time_base / stream.time_base)
        previous = None
        for index in range(4 if duration else 1):
            if index:
                source.seek((stream.start_time or 0) + index * duration // 4, stream=stream)
            for frame in source.decode(stream):
                if time.monotonic() >= deadline:
                    return frames
                if frame.pts is not None and index and frame.pts < (stream.start_time or 0) + index * duration // 4:
                    continue
                if frame.pts is None or (previous is not None and frame.pts <= previous):
                    break
                previous = frame.pts
                seconds = max(0.0, float((frame.pts - (stream.start_time or 0)) * stream.time_base))
                scale = min(1, 896 / max(frame.width, frame.height))
                image = frame.to_image(width=max(1, int(frame.width * scale)), height=max(1, int(frame.height * scale)))
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=85)
                frames.append((seconds, _prepare_image(out.getvalue())))
                break
    return frames


def sampled_messages(messages):
    updated = list(messages)
    message = updated[-1]
    content = []
    try:
        for part in message["content"]:
            if part["type"] != "video_url":
                content.append(part)
                continue
            frames = _frames(part["video_url"]["url"])
            if not frames:
                raise ValueError("Empty video")
            content.append({"type": "text", "text": (
                f"Only {len(frames)} chronological stills were available. "
                "Use any supplied transcript for speech. Do not infer sound or continuous motion from stills."
            )})
            for seconds, image in frames:
                content.extend(({"type": "text", "text": f"Frame at {seconds:.3f} seconds"}, image))
    except Exception:
        raise ImageUnavailable("I couldn't read that video. Try a shorter MP4 clip.") from None
    updated[-1] = {**message, "content": content}
    return updated
