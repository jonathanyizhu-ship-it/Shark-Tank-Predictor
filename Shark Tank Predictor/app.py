from flask import Flask, render_template, request
import pandas as pd
from knn import classify, unknown_data_normalizer, shark_pitch, shark_pitch_labels

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get form data and convert to floats
    

    market_value = float(request.form["market_value"])
    revenue = float(request.form["revenue"])
    profit = float(request.form["profit"])
    years = float(request.form["years_of_operation"])
    debt = float(request.form["debt"])
    sales = float(request.form["sales"])

    # Arrange in the order your KNN expects
    unknown_data = [market_value, revenue, profit, years, debt, sales]

    
    # Get prediction
    prediction = classify(unknown_data, shark_pitch, shark_pitch_labels, k=1, title_col = "Title")

    # Render home.html again with result
    return render_template("home.html", result=prediction)

if __name__ == "__main__":
    app.run(debug=True)
