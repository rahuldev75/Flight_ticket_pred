from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# LOAD MODELS

rf_model = pickle.load(open('rf_random.pkl', 'rb'))

linear_model = pickle.load(open('linear.pkl', 'rb'))

decision_model = pickle.load(open('decision.pkl', 'rb'))

knn_model = pickle.load(open('knn.pkl', 'rb'))

# MODEL PERFORMANCE METRICS

model_scores = {

    "Random Forest": {

        "r2": "0.80",

        "mae": "1200",

        "rmse": "1800"
    },

    "Linear Regression": {

        "r2": "0.72",

        "mae": "2100",

        "rmse": "2600"
    },

    "Decision Tree": {

        "r2": "0.84",

        "mae": "1000",

        "rmse": "1500"
    },

    "KNN": {

        "r2": "0.76",

        "mae": "1700",

        "rmse": "2200"
    }

}


@app.route('/', methods=['GET', 'POST'])

def home():

    prediction = None

    selected_model = None

    r2_score = None

    mae = None

    rmse = None

    form_data = {}

    if request.method == "POST":

        try:

            # SAVE FORM DATA

            form_data = request.form

            # GET INPUTS

            model_name = request.form['model_name']

            airline = request.form['airline']

            source = request.form['source']

            destination = request.form['destination']

            journey_date = request.form['journey_date']

            dep_time = request.form['dep_time']

            arrival_time = request.form['arrival_time']

            duration_hours = int(request.form['duration_hours'])

            duration_mins = int(request.form['duration_mins'])

            stops = int(request.form['stops'])

            # SELECT MODEL

            if model_name == "Random Forest":

                model = rf_model

            elif model_name == "Linear Regression":

                model = linear_model

            elif model_name == "Decision Tree":

                model = decision_model

            elif model_name == "KNN":

                model = knn_model

            # TEMPORARY FEATURE VECTOR

            final_features = np.array([[
                
                stops,
                duration_hours,
                duration_mins,

                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0

            ]])

            # PREDICT

            output = model.predict(final_features)

            prediction = round(output[0], 2)

            # METRICS

            selected_model = model_name

            r2_score = model_scores[model_name]["r2"]

            mae = model_scores[model_name]["mae"]

            rmse = model_scores[model_name]["rmse"]

        except Exception as e:

            prediction = f"Error: {str(e)}"

    return render_template(

        'index.html',

        prediction_text=prediction,

        selected_model=selected_model,

        r2_score=r2_score,

        mae=mae,

        rmse=rmse,

        form_data=form_data

    )


if __name__ == "__main__":

    app.run(debug=True)