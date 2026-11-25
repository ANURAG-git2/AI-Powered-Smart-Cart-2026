
import pandas as pd
import random
import os

rows = []

for _ in range(2000):

    price = random.randint(100, 5000)
    rating = round(random.uniform(2.5, 5.0), 1)
    reviews = random.randint(0, 25000)
    delivery_days = random.randint(1, 7)

    score = 0

    # Price factor
    if price <= 1500:
        score += 1

    # Rating factor
    if rating >= 4.3:
        score += 1

    # Reviews factor
    if reviews >= 5000:
        score += 1

    # Delivery factor
    if delivery_days <= 3:
        score += 1


    if score >= 3:
        label = "BUY"
    else:
        label = "NOT BUY"


    rows.append([
        price,
        rating,
        reviews,
        delivery_days,
        label
    ])


df = pd.DataFrame(
    rows,
    columns=[
        "price",
        "rating",
        "reviews",
        "delivery_days",
        "label"
    ]
)


# create ml folder if not exists
os.makedirs("ml", exist_ok=True)


df.to_csv(
    "ml/dataset.csv",
    index=False
)


print("Dataset Generated Successfully")
print(df["label"].value_counts())

