import os
import json
import sqlite3
import random
from datetime import datetime
from django.shortcuts import render
from django.conf import settings

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_CLEANED_DIR = os.path.join(BASE_DIR, 'data_cleaned')
DB_PATH = os.path.join(BASE_DIR, 'long_term_memory.db')

def landing(request):
    """Landing page"""
    return render(request, 'landing.html')

def dashboard(request):
    """Dashboard - Today View"""
    # 1. Total Memories (Files in data_cleaned)
    memories = []
    for root, dirs, files in os.walk(DATA_CLEANED_DIR):
        for file in files:
            if file.endswith('.json'):
                try:
                    with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        memories.append(data)
                except:
                    continue

    # 2. Total Conversations
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM conversations")
    conv_count = cursor.fetchone()[0]
    
    # 3. Top Topics
    cursor.execute("SELECT topics FROM conversations WHERE topics IS NOT NULL AND topics != ''")
    all_topics = []
    for row in cursor.fetchall():
        all_topics.extend([t.strip() for t in row[0].split(',')])
    
    top_topics = sorted(set(all_topics), key=all_topics.count, reverse=True)[:5]
    
    # 4. Memory Spotlight (Random recent memory)
    spotlight = random.choice(memories) if memories else None
    
    # 5. Recent Conversations
    cursor.execute("SELECT question, answer, timestamp FROM conversations ORDER BY timestamp DESC LIMIT 3")
    recent_convs = [{"question": r[0], "answer": r[1], "time": r[2]} for r in cursor.fetchall()]
    
    conn.close()
    
    context = {
        "stats": {
            "total_memories": len(memories),
            "total_conversations": conv_count,
            "top_topics": top_topics
        },
        "spotlight": spotlight,
        "recent_conversations": recent_convs
    }
    return render(request, 'dashboard.html', context)

def conversation(request):
    """Conversation Interface"""
    return render(request, 'conversation.html')

def memory_explorer(request):
    """Memory Explorer Page"""
    memories = []
    # Map categories to accent colors
    category_colors = {
        'study': '#8b5cf6', # Purple
        'work': '#00bfa6',  # Teal
        'health': '#4ecdc4', # Soft Teal
        'default': '#f8f9fa' # White
    }
    
    for root, dirs, files in os.walk(DATA_CLEANED_DIR):
        for file in files:
            if file.endswith('.json'):
                try:
                    with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        
                        # Clean the path for display
                        raw_path = data.get('organized_path', '')
                        display_path = raw_path.replace('data_cleaned\\', '').replace('\\', ' › ')
                        data['display_name'] = display_path or file.replace('.json', '')
                        
                        # Add accent color
                        cat = data.get('category', 'default').lower()
                        data['accent_color'] = category_colors.get(cat, category_colors['default'])
                        
                        # Add random positioning for the constellation effect
                        data['pos_x'] = random.randint(5, 90)
                        data['pos_y'] = random.randint(10, 85)
                        memories.append(data)
                except:
                    continue
    
    return render(request, 'memory_explorer.html', {'memories': memories})

def evolution(request):
    """Personal Evolution Page"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Conversation History for Timeline
    cursor.execute("SELECT question, answer, topics, timestamp FROM conversations ORDER BY timestamp DESC")
    history = []
    for row in cursor.fetchall():
        history.append({
            "question": row[0],
            "answer": row[1],
            "topics": [t.strip() for t in row[2].split(',')] if row[2] else [],
            "timestamp": row[3]
        })
    
    # 2. Topic Growth
    cursor.execute("SELECT topics FROM conversations")
    topic_counts = {}
    for row in cursor.fetchall():
        if row[0]:
            for t in row[0].split(','):
                t = t.strip()
                topic_counts[t] = topic_counts.get(t, 0) + 1
    
    sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
    
    conn.close()
    
    context = {
        "history": history,
        "topic_counts": sorted_topics[:6],
        "total_conversations": len(history)
    }
    return render(request, 'evolution.html', context)
