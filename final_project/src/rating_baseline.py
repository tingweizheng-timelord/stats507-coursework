"""

Auxiliary TF-IDF + logistic-regression rating classifier from the proposal. It shows that review
text carries rating information; it does NOT measure complaint-detection accuracy.

"""

import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score
from .config import OUT,SEED
def run(d):
    tr,te=train_test_split(d,test_size=.2,random_state=SEED,stratify=d.rating)
    v=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=80000,sublinear_tf=True)
    a,b=v.fit_transform(tr.text),v.transform(te.text)
    model=LogisticRegression(max_iter=700,C=2).fit(a,tr.rating)
    p=model.predict(b)
    low=LogisticRegression(max_iter=700,C=2,class_weight='balanced').fit(a,tr.rating.le(2)).predict(b)
    result={'train_n':len(tr),'test_n':len(te),'majority_accuracy':float((te.rating==tr.rating.mode()[0]).mean()),
            'accuracy':accuracy_score(te.rating,p),'macro_f1':f1_score(te.rating,p,average='macro'),
            'within_one_star':float(np.mean(abs(p-te.rating)<=1)),'low_rating_f1':f1_score(te.rating.le(2),low),
            'warning':'These metrics predict ratings, not complaint detection accuracy.'}
    (OUT/'rating_baseline.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    from .prepare import read_eligible
    run(read_eligible())
