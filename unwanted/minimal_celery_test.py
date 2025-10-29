"""
Minimal Celery test to isolate the "not enough values to unpack" error
"""
from celery import Celery

# Create the most basic Celery app possible
app = Celery('minimal_test')
app.conf.update(
    broker_url='redis://localhost:6379/0',
    result_backend='redis://localhost:6379/0',
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json'
)

@app.task
def simple_test(message):
    """The simplest possible task"""
    print(f"Task executed: {message}")
    return f"Success: {message}"

@app.task
def whatsapp_test():
    """Test WhatsApp sending with minimal code"""
    try:
        from twilio.rest import Client
        
        account_sid = "AC3456aa9710058e08d8dd484e8fd6e34e"
        auth_token = "172808380df11588be4d1de71949f4f8"
        from_whatsapp = "whatsapp:+14155238886"
        to_whatsapp = "whatsapp:+916281270645"
        
        client = Client(account_sid, auth_token)
        
        message = client.messages.create(
            body="Minimal Celery test message",
            from_=from_whatsapp,
            to=to_whatsapp
        )
        
        print(f"Message sent! SID: {message.sid}")
        return {"status": "success", "sid": message.sid}
        
    except Exception as e:
        print(f"Error: {e}")
        return {"status": "error", "error": str(e)}

if __name__ == '__main__':
    print("Starting minimal Celery worker...")
    app.start()
