import sys
sys.path.insert(0, r'C:\Users\rites\OneDrive\Desktop\EvalAI')
from src.features import extract_features
import joblib, pandas as pd

VEC = r'C:\Users\rites\OneDrive\Desktop\EvalAI\models\tfidf_vectorizer.pkl'
XGB = r'C:\Users\rites\OneDrive\Desktop\EvalAI\models\xgboost_model.pkl'
vec = joblib.load(VEC)
model = joblib.load(XGB)

tests = [
    ('Precision Recall paraphrased',
     'Precision tells us how many of our predicted positives are actually correct, and Recall tells us how many of the real positives we successfully identified.',
     'Precision measures the proportion of true positive predictions among all positive predictions, while Recall measures the proportion of true positives identified out of all actual positives.'),
    ('Circular',
     'Linear regression predicts outcomes. It is called linear regression because it uses linear regression to do linear predictions.',
     'Linear regression is a supervised learning algorithm that models relationship between variables using a best-fit line to predict continuous outcomes by minimizing mean squared error.'),
]

for label, s, ref in tests:
    df = pd.DataFrame([{'provided_answer': s, 'reference_answer': ref, 'question': ''}])
    feats, _ = extract_features(df, vectorizer=vec, is_train=False)
    tfidf = float(feats['tfidf_similarity'].iloc[0])
    jac   = float(feats['jaccard_similarity'].iloc[0])
    ml    = float(model.predict(feats)[0])
    print(f'[{label}]  tfidf={tfidf:.3f}  jaccard={jac:.3f}  ml={ml:.3f}')
