from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
import gdown  # ✅ added for downloading from Google Drive

app = Flask(__name__)

# ==============================
# 🔽 CONFIGURATION SECTION
# ==============================

# Google Drive direct download links (replace with your own IDs)
# Example: https://drive.google.com/file/d/1AbCdE12345/view?usp=sharing → ID is 1AbCdE12345
MODEL_URL = "https://drive.google.com/uc?id=1jXfwK5LxYsXQhYsrDDiqICTDK5eJJ02t"
PREPROCESSOR_URL = "https://drive.google.com/uc?id=1amy4bySSUdRPCuQclXb5W_awo-G3QM-o"


MODEL_PATH = "rf_model.pkl"
PREPROCESSOR_PATH = "preprocessor.pkl"

# ==============================
# 🔽 DOWNLOAD MODEL FILES IF MISSING
# ==============================
def ensure_model_files():
    if not os.path.exists(MODEL_PATH):
        print("Downloading model file from Drive...")
        gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

    if not os.path.exists(PREPROCESSOR_PATH):
        print("Downloading preprocessor file from Drive...")
        gdown.download(PREPROCESSOR_URL, PREPROCESSOR_PATH, quiet=False)

# Call function at startup
ensure_model_files()

# ==============================
# 🔽 LOAD MODEL AND PREPROCESSOR
# ==============================
print("Loading model and preprocessor...")
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

label_encoders = preprocessor['label_encoders']
scaler = preprocessor['scaler']

# ==============================
# 🔽 ROUTES
# ==============================
@app.route('/')
def home():
    states = label_encoders['STATE'].classes_
    districts = label_encoders['District Name'].classes_
    markets = label_encoders['Market Name'].classes_
    commodities = label_encoders['Commodity'].classes_
    varieties = label_encoders['Variety'].classes_
    grades = label_encoders['Grade'].classes_
    return render_template(
        'index.html',
        states=states,
        districts=districts,
        markets=markets,
        commodities=commodities,
        varieties=varieties,
        grades=grades
    )

@app.route('/predict', methods=['POST'])
def predict():
    def encode_or_default(val, col):
        le = label_encoders[col]
        try:
            return le.transform([val])[0]
        except:
            return -1

    # Collect and encode input data
    data = {
        'STATE': encode_or_default(request.form['STATE'], 'STATE'),
        'District Name': encode_or_default(request.form['District Name'], 'District Name'),
        'Market Name': encode_or_default(request.form['Market Name'], 'Market Name'),
        'Commodity': encode_or_default(request.form['Commodity'], 'Commodity'),
        'Variety': encode_or_default(request.form['Variety'], 'Variety'),
        'Grade': encode_or_default(request.form['Grade'], 'Grade'),
        'Year': int(request.form['Year']),
        'Month': int(request.form['Month']),
        'Min_Price': float(request.form['Min_Price']),
        'Max_Price': float(request.form['Max_Price'])
    }

    # Scale prices
    scaled = scaler.transform([[data['Min_Price'], data['Max_Price']]])[0]
    data['Min_Price'], data['Max_Price'] = scaled[0], scaled[1]

    # Create input DataFrame
    feature_order = [
        'STATE', 'District Name', 'Market Name', 'Commodity',
        'Variety', 'Grade', 'Min_Price', 'Max_Price', 'Year', 'Month'
    ]
    input_df = pd.DataFrame([[data[col] for col in feature_order]], columns=feature_order)

    # Make prediction
    prediction = model.predict(input_df)[0]
    prediction = round(prediction, 2)

    # Construct date string from user input
    year = data['Year']
    month = data['Month']
    pred_date = f"{year}-{month:02d}-01"

    commodity_name = request.form['Commodity']
    return render_template('result.html',
                           commodity=commodity_name,
                           prediction=prediction,
                           date=pred_date)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)  # ✅ changed for Render compatibility
