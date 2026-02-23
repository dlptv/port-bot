"""
Telegram Bot utility: notifications + incoming message polling.

Sends messages and documents to a single authorized user.
Polls for incoming photos/text to update portfolio via screenshots.
On first use, resolves the chat_id for the configured username
by polling getUpdates (user must send /start to the bot first).
The chat_id is cached in data/tg_chat_id for subsequent use.
"""

import os
import json
import logging
import time

import requests

logger = logging.getLogger(__name__)

TG_API = "https://api.telegram.org/bot{token}/{method}"
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "")
TG_ALLOWED_USERNAME = os.getenv("TG_ALLOWED_USERNAME", "dmlap")
CHAT_ID_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "tg_chat_id")
MAX_MESSAGE_LENGTH = 4096
MAX_RETRIES = 3
RETRY_BACKOFF = 2


def _api(method: str, **kwargs) -> dict | None:
    url = TG_API.format(token=TG_BOT_TOKEN, method=method)
    req_timeout = kwargs.pop("timeout", 30)
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, **kwargs, timeout=req_timeout)
            data = resp.json()
            if data.get("ok"):
                return data.get("result")
            logger.warning("Telegram API %s error: %s", method, data.get("description"))
            if resp.status_code == 429:
                retry_after = data.get("parameters", {}).get("retry_after", RETRY_BACKOFF ** (attempt + 1))
                time.sleep(retry_after)
                continue
            return None
        except Exception as e:
            logger.warning("Telegram API %s failed (attempt %d): %s", method, attempt + 1, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF ** (attempt + 1))
    return None


def _load_chat_id() -> int | None:
    try:
        with open(CHAT_ID_FILE, "r") as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return None


def _save_chat_id(chat_id: int):
    os.makedirs(os.path.dirname(CHAT_ID_FILE), exist_ok=True)
    with open(CHAT_ID_FILE, "w") as f:
        f.write(str(chat_id))


def resolve_chat_id() -> int | None:
    """Find the chat_id for the allowed username by polling getUpdates.
    The user must have sent /start to the bot at least once."""
    cached = _load_chat_id()
    if cached:
        return cached

    if not TG_BOT_TOKEN:
        logger.error("TG_BOT_TOKEN not set")
        return None

    result = _api("getUpdates", json={"limit": 100})
    if not result:
        logger.error(
            "No updates from Telegram. Send /start to @tgf94_bot from @%s first.",
            TG_ALLOWED_USERNAME,
        )
        return None

    for update in result:
        msg = update.get("message", {})
        user = msg.get("from", {})
        username = user.get("username", "")
        if username == TG_ALLOWED_USERNAME:
            chat_id = msg["chat"]["id"]
            _save_chat_id(chat_id)
            logger.info("Resolved chat_id %d for @%s", chat_id, TG_ALLOWED_USERNAME)
            return chat_id

    logger.error(
        "No message from @%s found. Send /start to @tgf94_bot first.",
        TG_ALLOWED_USERNAME,
    )
    return None


def send_message(text: str, parse_mode: str = "HTML") -> bool:
    """Send a text message. Splits into chunks if exceeding 4096 chars."""
    chat_id = resolve_chat_id()
    if not chat_id:
        return False

    chunks = _split_message(text, MAX_MESSAGE_LENGTH)
    success = True
    for chunk in chunks:
        result = _api("sendMessage", json={
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        })
        if result is None:
            success = False
        if len(chunks) > 1:
            time.sleep(0.5)  # avoid rate limits on multi-part messages

    return success


def send_document(content: bytes, filename: str, caption: str = "") -> bool:
    """Send a file as a Telegram document."""
    chat_id = resolve_chat_id()
    if not chat_id:
        return False

    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption[:1024]
        data["parse_mode"] = "HTML"

    result = _api("sendDocument", data=data, files={
        "document": (filename, content, "text/html"),
    })
    return result is not None


def send_alert(title: str, body: str, severity: str = "info") -> bool:
    """Send a formatted alert message."""
    severity_icon = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}.get(severity, "📌")
    text = f"{severity_icon} <b>{_escape(title)}</b>\n\n{body}"
    return send_message(text)


def send_digest(html_content: str, digest_date: str) -> bool:
    """Send weekly digest as an HTML document with a summary caption."""
    caption = f"📊 <b>Portfolio Intelligence Brief — Week of {digest_date}</b>"
    return send_document(
        content=html_content.encode("utf-8"),
        filename=f"digest_{digest_date.replace(' ', '_').replace(',', '')}.html",
        caption=caption,
    )


def _escape(text: str) -> str:
    """Escape HTML special chars for Telegram HTML parse mode."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _split_message(text: str, max_len: int) -> list[str]:
    """Split a message into chunks that fit Telegram's limit."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break

        # Try to split at a newline
        split_at = text.rfind("\n", 0, max_len)
        if split_at < max_len // 2:
            # No good newline, split at space
            split_at = text.rfind(" ", 0, max_len)
        if split_at < max_len // 2:
            # No good split point, hard split
            split_at = max_len

        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")

    return chunks


# ----- Incoming message polling -----

TG_FILE_URL = "https://api.telegram.org/file/bot{token}/{file_path}"
POLL_TIMEOUT = 30  # long-polling timeout in seconds
MEDIA_GROUP_WAIT = 2.0  # seconds to wait for more photos in a media group


def download_photo(file_id: str) -> bytes | None:
    """Download a photo by file_id. Returns raw bytes or None."""
    file_info = _api("getFile", json={"file_id": file_id})
    if not file_info:
        return None

    file_path = file_info.get("file_path")
    if not file_path:
        return None

    url = TG_FILE_URL.format(token=TG_BOT_TOKEN, file_path=file_path)
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.content
        logger.warning("Photo download failed: HTTP %d", resp.status_code)
    except Exception as e:
        logger.warning("Photo download failed: %s", e)
    return None


def poll_updates(callback):
    """
    Long-polling loop. Calls callback(images, text, chat_id) for each valid
    message (or media group) from TG_ALLOWED_USERNAME.

    callback signature: callback(images: list[bytes], text: str | None, chat_id: int)

    This function runs forever. Run it in a daemon thread.
    """
    offset = 0
    logger.info("Telegram bot polling started (allowed user: @%s)", TG_ALLOWED_USERNAME)

    while True:
        try:
            result = _api(
                "getUpdates",
                json={"offset": offset, "timeout": POLL_TIMEOUT},
                timeout=POLL_TIMEOUT + 5,
            )
            if not result:
                continue

            # Group updates by media_group_id
            media_groups: dict[str, list[dict]] = {}
            standalone: list[dict] = []

            for update in result:
                offset = max(offset, update["update_id"] + 1)
                msg = update.get("message")
                if not msg:
                    continue

                # Security: only process from allowed user
                username = msg.get("from", {}).get("username", "")
                if username != TG_ALLOWED_USERNAME:
                    continue

                mg_id = msg.get("media_group_id")
                if mg_id:
                    media_groups.setdefault(mg_id, []).append(msg)
                else:
                    standalone.append(msg)

            # Wait briefly for media group stragglers
            if media_groups:
                time.sleep(MEDIA_GROUP_WAIT)
                extra = _api(
                    "getUpdates",
                    json={"offset": offset, "timeout": 0},
                    timeout=10,
                )
                if extra:
                    for update in extra:
                        offset = max(offset, update["update_id"] + 1)
                        msg = update.get("message")
                        if not msg:
                            continue
                        username = msg.get("from", {}).get("username", "")
                        if username != TG_ALLOWED_USERNAME:
                            continue
                        mg_id = msg.get("media_group_id")
                        if mg_id and mg_id in media_groups:
                            media_groups[mg_id].append(msg)
                        elif mg_id:
                            media_groups.setdefault(mg_id, []).append(msg)
                        else:
                            standalone.append(msg)

            # Process media groups
            for mg_id, messages in media_groups.items():
                images = []
                text = None
                chat_id = messages[0]["chat"]["id"]
                for msg in messages:
                    photo = msg.get("photo")
                    if photo:
                        # Get largest photo (last in array)
                        largest = photo[-1]
                        img_bytes = download_photo(largest["file_id"])
                        if img_bytes:
                            images.append(img_bytes)
                    caption = msg.get("caption")
                    if caption and not text:
                        text = caption

                if images:
                    _safe_callback(callback, images, text, chat_id)

            # Process standalone messages
            for msg in standalone:
                chat_id = msg["chat"]["id"]
                images = []
                text = msg.get("text") or msg.get("caption")

                photo = msg.get("photo")
                if photo:
                    largest = photo[-1]
                    img_bytes = download_photo(largest["file_id"])
                    if img_bytes:
                        images.append(img_bytes)

                if images or text:
                    _safe_callback(callback, images, text, chat_id)

        except Exception as e:
            logger.error("Poll loop error: %s", e)
            time.sleep(5)


def _safe_callback(callback, images, text, chat_id):
    """Run callback with error handling."""
    try:
        callback(images, text, chat_id)
    except Exception as e:
        logger.error("Bot callback error: %s", e)
