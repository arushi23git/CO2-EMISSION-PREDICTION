from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("carbon_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        data = {
            "ENGINESIZE": float(request.form["engine"]),
            "CYLINDERS": int(request.form["cylinders"]),
            "FUELCONSUMPTION_COMB": float(request.form["fuel_consumption"]),
            "FUELTYPE": request.form["fuel_type"]
        }

        df = pd.DataFrame([data])
        prediction = model.predict(df)[0]

        return render_template("result.html", result=round(prediction,2))

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)