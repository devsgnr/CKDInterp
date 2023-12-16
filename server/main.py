import socket

host_name = socket.gethostname()
ip_address = socket.gethostbyname(host_name)

from flask import Flask

app = Flask(__name__)


@app.route("/")
def hello():
    return "Hello World!"


if __name__ == "__main__":
    app.run(host=ip_address, port=3000)
