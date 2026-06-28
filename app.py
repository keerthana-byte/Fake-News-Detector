from flask import Flask, render_template, request
import re
import nltk
import pickle
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from newspaper import Article   # Required for URL extraction

app = Flask(__name__, template_folder='./templates', static_folder='./static')

# Load saved model and vectorizer
loaded_model = pickle.load(open("model.pkl", 'rb'))
vector = pickle.load(open("vector.pkl", 'rb'))

lemmatizer = WordNetLemmatizer()
stpwrds = set(stopwords.words('english'))


# ----------------------------------------------
# 1️⃣ Fake News Detection for TEXT INPUT
# ----------------------------------------------
def fake_news_det(news):
    review = re.sub(r'[^a-zA-Z\s]', '', news)
    review = review.lower()
    review = nltk.word_tokenize(review)

    cleaned_words = []
    for word in review:
        if word not in stpwrds:
            cleaned_words.append(lemmatizer.lemmatize(word))

    input_data = [' '.join(cleaned_words)]
    vectorized_input_data = vector.transform(input_data)
    prediction = loaded_model.predict(vectorized_input_data)

    return prediction


# ----------------------------------------------
# 2️⃣ URL News Extraction + Fake News Detection
# ----------------------------------------------
def analyze_url_news(url):
    try:
        article = Article(url)
        article.download()
        article.parse()
        article.nlp()

        text = article.text
        prediction = fake_news_det(text)

        return {
            "title": article.title,
            "summary": article.summary,
            "text": text,
            "prediction": prediction
        }
    except Exception as e:
        return {"error": str(e)}


# ----------------------------------------------
# ROUTES
# ----------------------------------------------

# Home Route
@app.route('/')
def home():
    return render_template('index.html')


# TEXT Prediction Route
@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['news']
    pred = fake_news_det(message)

    if pred[0] == 1:
        result = "Prediction of the News : Looking Fake News 📰"
    else:
        result = "Prediction of the News : Looking Real News 📰"

    return render_template("prediction.html", prediction_text=result)


# URL Prediction Route  ✔ (FINISHED, CLEAN, PROPER ROUTING)
@app.route('/predict_url', methods=['POST'])
def predict_url():
    url = request.form['news_url']
    result = analyze_url_news(url)

    # Handle errors
    if "error" in result:
        return render_template(
            "prediction.html",
            prediction_text="❌ Invalid URL or extraction failed."
        )

    pred = result["prediction"]

    if pred[0] == 1:
        verdict = "The URL contains Fake News 📰"
    else:
        verdict = "The URL contains Real News 📰"

    return render_template(
        "prediction.html",
        prediction_text=verdict,
        extracted_title=result["title"],
        extracted_summary=result["summary"]
    )


# Run App
if __name__ == '__main__':
    app.run(debug=True)
