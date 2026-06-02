from flask import Flask
from flask import render_template
from flask import request

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

def calculate_score(resume, job):

    texts = [resume, job]

    vectorizer = CountVectorizer()

    matrix = vectorizer.fit_transform(texts)

    similarity = cosine_similarity(matrix)

    score = similarity[0][1]

    return round(score * 100, 2)

@app.route("/", methods=["GET", "POST"])
def home():

    score = None

    if request.method == "POST":

        resume = request.form["resume"]

        job = request.form["job"]

        score = calculate_score(resume, job)

    return render_template(
        "index.html",
        score=score
    )

if __name__ == "__main__":
    app.run(debug=True)