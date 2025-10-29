#!/usr/bin/env python3
"""
Raw Redis list consumers for Dunitt (no Celery).

Consumes:
  - reid_whatsapp_queue   (expects data.message_type, data.user_name, etc.)
  - reid_openai_queue     (expects data.task_type, data.user_name, data.context)

Environment (override as needed):
  REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_PASSWORD
  TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, TWILIO_TO
  CLEAR_QUEUES_ON_STARTUP=1  -> delete old items at boot (optional)

Run:
  set REDIS_DB=0
  python simple_celery_workers.py
"""

import os
import sys
import json
import time
import threading
import signal
from datetime import datetime

# ---------------- Config ----------------
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")

QUEUE_WHATSAPP = os.getenv("QUEUE_WHATSAPP", "reid_whatsapp_queue")
QUEUE_OPENAI   = os.getenv("QUEUE_OPENAI",   "reid_openai_queue")

# Twilio (kept compatible with your previous script)
TWILIO_SID   = os.getenv("TWILIO_SID",   "AC3456aa9710058e08d8dd484e8fd6e34e")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN", "172808380df11588be4d1de71949f4f8")
TWILIO_FROM  = os.getenv("TWILIO_FROM",  "whatsapp:+14155238886")
TWILIO_TO    = os.getenv("TWILIO_TO",    "whatsapp:+916281270645")

# Optional: purge old items at boot (0/1)
CLEAR_QUEUES_ON_STARTUP = os.getenv("CLEAR_QUEUES_ON_STARTUP", "0") == "1"

RUNNING = True
THREADS = []

# ---------------- Redis / Twilio ----------------
try:
    import redis
except Exception:
    print("Please install redis-py:  pip install redis")
    raise

def get_redis():
    return redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        password=REDIS_PASSWORD,
        decode_responses=True,
        socket_timeout=5,
        socket_connect_timeout=5,
    )

def get_twilio():
    if not (TWILIO_SID and TWILIO_TOKEN):
        return None
    try:
        from twilio.rest import Client
        return Client(TWILIO_SID, TWILIO_TOKEN)
    except Exception:
        return None

# ---------------- Helpers ----------------
def log_queue_lengths(tag, r):
    try:
        w = r.llen(QUEUE_WHATSAPP)
        o = r.llen(QUEUE_OPENAI)
        print(f"[{tag}] LLEN {QUEUE_WHATSAPP}={w} {QUEUE_OPENAI}={o} (db={REDIS_DB} host={REDIS_HOST})")
    except Exception as e:
        print(f"[{tag}] LLEN error: {e}")

def clear_queues(r):
    try:
        r.delete(QUEUE_WHATSAPP)
        r.delete(QUEUE_OPENAI)
        print(f"[BOOT] Cleared {QUEUE_WHATSAPP} and {QUEUE_OPENAI}")
    except Exception as e:
        print(f"[BOOT] Clear error: {e}")

# ---------------- WhatsApp / OpenAI handlers ----------------
def _render_whatsapp_body(message_type, user_name, data):
    # Always acknowledge by username
    if message_type == "welcome":
        t = data.get("recognition_time") or datetime.now().isoformat()
        gid = data.get("global_id", "?")
        conf = data.get("confidence", "?")
        method = data.get("recognition_method", "REID")
        return (
            f"*Welcome to Dunitt!*\n\n"
            f"Hi {user_name}, let’s rock it today! 💪\n"
            f"• Global ID: {gid}\n"
            f"• Confidence: {conf}\n"
            f"• Time: {t}\n"
            f"• Method: {method}\n\n"
            f"Your AI fitness journey starts now."
        )
    # fallback / generic
    return f"Hi {user_name}! ({message_type}) @ {datetime.now().strftime('%H:%M:%S')}"

def send_whatsapp_message(message_type, user_name, data):
    """
    Signature kept the same as your previous working version.
    """
    user_name = (user_name or "").strip()
    if not user_name:
        print("[WHATSAPP] Skipped: user_name is missing in payload.")
        return False

    body = data.get("body") or _render_whatsapp_body(message_type, user_name, data)
    client = get_twilio()
    to_number = data.get("to") or TWILIO_TO

    if client and to_number:
        try:
            msg = client.messages.create(from_=TWILIO_FROM, to=to_number, body=body)
            print(f"[WHATSAPP] Sent to {user_name} (sid={msg.sid})")
            return True
        except Exception as e:
            print(f"[WHATSAPP] Twilio send failed for {user_name}: {e}")
            return False

    # Dry-run still counts as consumed
    print(f"[WHATSAPP] (dry-run) -> {user_name} [{to_number or '<NO_TO_NUMBER_SET>'}]: {body}")
    return True

def process_openai_task(task_type, user_name, context):
    user_name = (user_name or "").strip()
    if not user_name:
        print("[OPENAI] Skipped: user_name is missing in payload.")
        return False
    # Plug your real OpenAI call here; we just log for now
    print(f"[OPENAI] {task_type} for {user_name} | ctx keys={list((context or {}).keys())}")
    return True

# ---------------- Consumers ----------------
def whatsapp_consumer():
    r = get_redis()
    print(f"[WHATSAPP] Connected to redis://{REDIS_HOST}:{REDIS_PORT}/{REDIS_DB}")
    processed = 0
    last_log = 0
    while RUNNING:
        try:
            # heartbeat: show queue depth every ~5s
            now = time.time()
            if now - last_log > 5:
                log_queue_lengths("WHATSAPP", r)
                last_log = now

            item = r.brpop(QUEUE_WHATSAPP, timeout=2)  # FIFO with LPUSH+BRPOP
            if not item:
                continue
            _, payload = item
            processed += 1
            print(f"[WHATSAPP] #{processed} popped: {payload[:140]}...")

            try:
                message = json.loads(payload)
            except json.JSONDecodeError:
                print("[WHATSAPP] Bad JSON, skipping")
                continue

            data = message.get("data", {}) or {}
            msg_type = data.get("message_type", "unknown")
            user = data.get("user_name", "Unknown")
            ok = send_whatsapp_message(msg_type, user, data)
            print(f"[WHATSAPP] #{processed} {'OK' if ok else 'FAIL'}  id={message.get('id')} ts={message.get('timestamp')}")
        except Exception as e:
            print(f"[WHATSAPP] Error: {e}")
            time.sleep(1)

def openai_consumer():
    r = get_redis()
    print(f"[OPENAI]  Connected to redis://{REDIS_HOST}:{REDIS_PORT}/{REDIS_DB}")
    processed = 0
    last_log = 0
    while RUNNING:
        try:
            now = time.time()
            if now - last_log > 5:
                log_queue_lengths("OPENAI", r)
                last_log = now

            item = r.brpop(QUEUE_OPENAI, timeout=2)
            if not item:
                continue
            _, payload = item
            processed += 1
            print(f"[OPENAI]  #{processed} popped: {payload[:140]}...")

            try:
                message = json.loads(payload)
            except json.JSONDecodeError:
                print("[OPENAI]  Bad JSON, skipping")
                continue

            data = message.get("data", {}) or {}
            task = data.get("task_type", "unknown")
            user = data.get("user_name", "Unknown")
            ctx  = data.get("context", {}) or {}
            ok = process_openai_task(task, user, ctx)
            print(f"[OPENAI]  #{processed} {'OK' if ok else 'FAIL'} id={message.get('id')} ts={message.get('timestamp')}")
        except Exception as e:
            print(f"[OPENAI]  Error: {e}")
            time.sleep(1)

# ---------------- Boot / Shutdown ----------------
def _shutdown(*_):
    global RUNNING
    RUNNING = False
    print("\n[SHUTDOWN] Stopping consumers...")

def main():
    # Basic connectivity
    try:
        r = get_redis()
        r.ping()
        print(f"[BOOT] Redis OK: redis://{REDIS_HOST}:{REDIS_PORT}/{REDIS_DB}")
        log_queue_lengths("BOOT", r)
        if CLEAR_QUEUES_ON_STARTUP:
            clear_queues(r)
            log_queue_lengths("POST-CLEAR", r)
    except Exception as e:
        print(f"[BOOT] Redis connection failed: {e}")
        return 1

    try:
        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
    except Exception:
        pass

    t1 = threading.Thread(target=whatsapp_consumer, name="WhatsAppConsumer", daemon=True)
    t2 = threading.Thread(target=openai_consumer,   name="OpenAIConsumer",   daemon=True)
    t1.start(); t2.start()
    THREADS[:] = [t1, t2]

    try:
        while RUNNING and any(t.is_alive() for t in THREADS):
            time.sleep(0.5)
    finally:
        for t in THREADS:
            t.join(timeout=3)
    return 0

if __name__ == "__main__":
    sys.exit(main())
