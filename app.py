from flask import Flask
from routes.predict_route import bp_predict
from src import config
import os

os.makedirs(config.dir_uploads,exist_ok=True)
os.makedirs(config.dir_results,exist_ok=True)

app = Flask(__name__)

app.register_blueprint(bp_predict)


if __name__ == '__main__':
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )

