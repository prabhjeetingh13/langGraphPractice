import sqlite3

conn = sqlite3.connect(database='conversation.db',check_same_thread=False)

def create_conversations_table():

    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            thread_id TEXT PRIMARY KEY,
            chat_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()


create_conversations_table()