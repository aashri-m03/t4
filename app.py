import os
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()


class RequestBody(BaseModel):
    query_id: str
    query: str
    candidates: list[str]


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


@app.post("/rank")
def rank(req: RequestBody):

    texts = [req.query] + req.candidates

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )

    embeddings = [x.embedding for x in response.data]

    query_embedding = embeddings[0]
    candidate_embeddings = embeddings[1:]

    scores = []

    for i, emb in enumerate(candidate_embeddings):
        score = cosine_similarity(query_embedding, emb)
        scores.append((i, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    top3 = [i for i, _ in scores[:3]]

    return {
        "ranking": top3
    }