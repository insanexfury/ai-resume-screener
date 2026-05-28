from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pandas as pd

def tfidf_features(texts,jd):
    tx=texts+jd
    tv= TfidfVectorizer(max_df=0.8, min_df=1, stop_words='english',ngram_range=(1,3))
    tfidf_matrix=tv.fit_transform(tx)
    feature_names=tv.get_feature_names_out()
    df_tfidfvect = pd.DataFrame(
        data=tfidf_matrix.toarray(),
        columns=feature_names
    )
    return df_tfidfvect
def feats_reduce(feats_df):

    dimrec = TruncatedSVD(
        n_components=30,
        n_iter=7,
        random_state=42
    )
    feats_red = dimrec.fit_transform(feats_df)
    feat_red = pd.DataFrame(feats_red)
    return feat_red