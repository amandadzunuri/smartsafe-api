from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("random_forest.pkl")

@app.route("/")
def home():
    return "API jalan!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    print(data)

    input_data = [[
        data["jenis_laporan"],
        data["lokasi"],
        data["aktivitas"],
        data["kondisi_lingkungan"],
        data["penggunaan_apd"],
        data["pelatihan_k3"],
        data["masa_kerja"],
        data["shift"],
        data["cuaca"]
    ]]

    print(input_data)

    hasil = model.predict(input_data)

    print(hasil)

    return jsonify({"prediksi": int(hasil[0])})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)