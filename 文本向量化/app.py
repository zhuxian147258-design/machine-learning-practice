from flask import Flask,render_template,request
import pickle
import jieba
app = Flask(__name__)
#加载模型
with open("model.pkl","rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl","rb") as f:
    vectorizer = pickle.load(f)
@app.route("/")
def index():
    return render_template("index.html")
@app.route("/predict",methods=["POST"])
def predict():
    text = request.form["content"]
    #分词
    words = jieba.lcut(text)
    #拼接
    sentence = " ".join(words)
    #向量化
    x = vectorizer.transform([sentence])
    #预测
    result = model.predict(x)[0]
    if result == 1:
        result = "差评 😡"
    else:
        result = "优质评价 😊"
    return render_template(
        "index.html",
        result=result,
        content=text
    )
if __name__=="__main__":
    app.run(debug=True)