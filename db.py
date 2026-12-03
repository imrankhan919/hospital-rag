import os
import psycopg
from pgvector.psycopg import register_vector
from dotenv import load_dotenv


load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

def get_connection():
    """Returns a psycopg3 connection with pgvector type support registered."""
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    register_vector(conn)
    return conn


def init_db():
    """Creates the hospital_chunks table and HNSW cosine similarity index."""
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS hospital_chunks (
            id BIGSERIAL PRIMARY KEY,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding vector(768) NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
            );
            """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS hospital_chunks_embedding_idx
            ON hospital_chunks
            USING hnsw (embedding vector_cosine_ops);
            """)
    conn.close()



if __name__ == "__main__":
    init_db()
    print("Database and pgvector schema initialized successfully.")