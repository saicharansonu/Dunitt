#!/usr/bin/env python3
"""
Debug script to check what's actually in Redis queues
"""
import redis
import json
import time

def check_redis_queues():
    """Check Redis queues in real time"""
    
    r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
    
    queue_names = ['reid_whatsapp_queue', 'reid_openai_queue']
    
    print("REDIS QUEUE DEBUGGER")
    print("=" * 40)
    
    # Show initial state
    for queue_name in queue_names:
        length = r.llen(queue_name)
        print(f"Initial {queue_name}: {length} messages")
    
    print("\nMonitoring queues in real-time...")
    print("(Run reid_tracker and watch for messages)")
    print("-" * 40)
    
    prev_lengths = {queue: r.llen(queue) for queue in queue_names}
    
    while True:
        try:
            time.sleep(1)
            
            for queue_name in queue_names:
                current_length = r.llen(queue_name)
                
                if current_length != prev_lengths[queue_name]:
                    print(f"\n{queue_name}: {prev_lengths[queue_name]} -> {current_length}")
                    
                    if current_length > prev_lengths[queue_name]:
                        # New messages added
                        print(f"  NEW MESSAGES ADDED!")
                        
                        # Show the newest message
                        messages = r.lrange(queue_name, 0, 0)  # Get first message
                        if messages:
                            try:
                                msg_data = json.loads(messages[0])
                                data = msg_data.get('data', {})
                                user_name = data.get('user_name', 'Unknown')
                                message_type = data.get('message_type', 'Unknown')
                                print(f"  Latest message: {message_type} for {user_name}")
                            except:
                                print(f"  Raw message: {messages[0][:100]}...")
                    
                    elif current_length < prev_lengths[queue_name]:
                        # Messages consumed
                        print(f"  MESSAGES CONSUMED!")
                    
                    prev_lengths[queue_name] = current_length
            
        except KeyboardInterrupt:
            print("\nStopping monitor...")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    check_redis_queues()
