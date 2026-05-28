from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
# Load embedding model
model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)
def embedding_similarity(
    resumes,
    jd
):
    # Create embeddings
    resume_embeddings = model.encode(resumes)
    jd_embedding = model.encode([jd])
    scores = []
    # Compare each resume
    for embedding in resume_embeddings:

        score = cosine_similarity(
            [embedding],
            jd_embedding
        )[0][0]

        scores.append(score)

    # Create dataframe
    results = pd.DataFrame({

        "Resume": [
            f"Resume {i+1}"
            for i in range(len(resumes))
        ],

        "Embedding Score": scores
    })


    return results