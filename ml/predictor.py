
# ============================================================
# BUY RECOMMENDATION PREDICTOR
# ============================================================

import joblib
import pandas as pd
from config import MODEL_PATH


class BuyRecommendationModel:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

    def predict(self, price, rating, reviews, delivery_days):

        data = pd.DataFrame([{
            "price": price,
            "rating": rating,
            "reviews": reviews,
            "delivery_days": delivery_days
        }])

        prediction = self.model.predict(data)[0]

        probability = max(self.model.predict_proba(data)[0])

        return prediction, round(probability * 100, 2)


