from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
def compute_similarity(feats_red):
    n_resumes= len(feats_red)-1
    resume_vec= feats_red.iloc[:n_resumes]
    jd_vec= feats_red.iloc[n_resumes]
    similarity_scores= []
    for i in range(n_resumes):
        score= cosine_similarity([resume_vec.iloc[i]], [jd_vec])
        similarity_scores.append(score[0][0])
    results= pd.DataFrame({
        'Resume': [f'Resume {i+1}' for i in range(n_resumes)],
        'Similarity Score': similarity_scores
    })
    return results